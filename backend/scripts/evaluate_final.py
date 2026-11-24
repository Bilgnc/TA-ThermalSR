"""Evaluasi final model ResidualThermalSR pada split val (2024).

- Load best_model.pth
- Ukur PSNR/SSIM/MAE per patch (data ternormalisasi [0,1], data_range=1.0)
- Baseline pembanding: bicubic upsampling (basis model)
- Simpan results/metrics/final_results_val_full.json (angka RESMI laporan)

PENTING: jangan tulis ke `final_results.json` — nama itu menampung evaluasi
subset 64 patch (PSNR ~64 dB) yang TIDAK representatif dan dilarang dikutip.

Usage:
    python backend/scripts/evaluate_final.py [--split val] [--limit N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import (CachedThermalSRDataset,
                                     PackedPatchDataset)
from src.models.residual_thermal_sr import ResidualThermalSR
from src.evaluation.evaluator import calculate_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None,
                    help="Batasi jumlah patch (untuk quick test)")
    ap.add_argument("--ckpt", default="outputs/checkpoints/best_model.pth")
    ap.add_argument("--patches", default="dataset/processed/patches")
    ap.add_argument("--packed", default=None,
                    help="Path dataset terpak. Jauh lebih cepat daripada membaca "
                         "puluhan ribu .npy (I/O-bound).")
    ap.add_argument("--dump-per-patch", default=None,
                    help="Simpan PSNR/SSIM/MAE per patch ke .npz (untuk audit distribusi).")
    ap.add_argument("--out", default=None,
                    help="Default: final_results_val_full.json (tanpa --limit) "
                         "atau final_results_subset{N}.json (dengan --limit)")
    args = ap.parse_args()

    # Cegah tabrakan nama dengan file subset lama yang dilarang dikutip.
    if args.out is None:
        args.out = ("results/metrics/final_results_subset%d.json" % args.limit
                    if args.limit else "results/metrics/final_results_val_full.json")
    if os.path.basename(args.out) == "final_results.json":
        raise SystemExit("Refuse: 'final_results.json' = file subset 64 patch yang "
                         "TIDAK representatif. Pakai --out lain.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck["model_state_dict"]
    cfg = ck.get("config", {}).get("model", {})
    # in_channels disimpulkan dari head.weight: (features, in_ch, 3, 3)
    in_channels = sd["head.weight"].shape[1]
    model = ResidualThermalSR(
        in_channels=in_channels,
        num_blocks=cfg.get("num_residual_blocks", 8),
        features=cfg.get("channels", 64),
        upscale_factor=cfg.get("upscale_factor", 4),
    )
    model.load_state_dict(sd)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: in={in_channels} blocks={cfg.get('num_residual_blocks')} "
          f"feat={cfg.get('channels')} scale={cfg.get('upscale_factor')} "
          f"params={n_params:,} | ckpt epoch={ck.get('epoch')}")

    if args.packed:
        ds = PackedPatchDataset(root_dir=args.packed, split=args.split, normalize=True,
                                temp_min=-10.0, temp_max=100.0)
        if args.limit:
            ds.names = ds.names[: args.limit]
    else:
        ds = CachedThermalSRDataset(args.patches, split=args.split,
                                    use_era5=False, normalize=True,
                                    temp_min=-10.0, temp_max=100.0)
        if args.limit:
            ds.patches = ds.patches[: args.limit]
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"Patches: {len(ds)}")

    up = args.split.upper()
    agg = {up: {"model": {"PSNR": [], "SSIM": [], "MAE": []},
                "bicubic": {"PSNR": [], "SSIM": [], "MAE": []}}}

    t0 = time.time()
    with torch.no_grad():
        for b in loader:
            lr = b["lr"].to(device)      # (B,1,24,24)
            hr = b["hr"].to(device)      # (B,1,96,96)
            pred = model(lr)             # (B,1,96,96)

            base = torch.nn.functional.interpolate(
                lr, scale_factor=model.upscale_factor,
                mode="bicubic", align_corners=False,
            )
            for name, out in (("model", pred), ("bicubic", base)):
                p = out.cpu().numpy()
                h = hr.cpu().numpy()
                msk = b.get("mask") if isinstance(b, dict) else None
                for i in range(p.shape[0]):
                    vm_i = msk[i, 0].numpy() if msk is not None else None
                    m = calculate_metrics(p[i, 0], h[i, 0],
                                          methods=("psnr", "ssim", "mae"),
                                          data_range=1.0, valid_mask=vm_i)
                    for k in m:
                        agg[up][name][k].append(m[k])
    elapsed = time.time() - t0

    res = {}
    # Agregasi TAHAN nilai tak hingga: pada dataset bicubic, sebagian patch
    # konstan membuat bicubic mereproduksi HR PERSIS -> PSNR = inf. Satu nilai
    # inf merusak mean dan std seluruh 26.335 patch (mean=inf, std=nan).
    # Karena itu mean/std/median dihitung HANYA dari nilai hingga, dan jumlah
    # nilai tak hingga dicatat eksplisit supaya tidak hilang dari laporan.
    for name, d in agg[up].items():
        res[name] = {}
        for k, v in d.items():
            arr = np.asarray(v, dtype=np.float64)
            finit = np.isfinite(arr)
            n_bad = int((~finit).sum())
            res[name][f"{k}_mean"] = float(np.mean(arr[finit])) if finit.any() else float("nan")
            res[name][f"{k}_std"] = float(np.std(arr[finit])) if finit.any() else float("nan")
            res[name][f"{k}_median"] = float(np.median(arr[finit])) if finit.any() else float("nan")
            res[name][f"{k}_n_nonfinite"] = n_bad
    if args.dump_per_patch:
        import numpy as _np
        nama = [p.get("name", str(i)) for i, p in enumerate(ds.patches[: len(agg[up]["model"]["PSNR"])])]
        simpan = {}
        for name, d in agg[up].items():
            for k, v in d.items():
                simpan[f"{name}__{k}"] = np.asarray(v, dtype=np.float64)
        simpan["nama"] = np.asarray(nama, dtype=object)
        _np.savez_compressed(args.dump_per_patch, **simpan)
        print(f"Per-patch disimpan: {args.dump_per_patch}")
    res["_meta"] = {
        "checkpoint": args.ckpt,
        "ckpt_epoch": ck.get("epoch"),
        "split": args.split,
        "n_patches": len(ds),
        "params": n_params,
        "device": device,
        "elapsed_s": round(elapsed, 1),
        "config": cfg,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    # D.2 — jejak asal-usul. JSON metrik TIDAK diubah (sha256 harus stabil);
    # semua provenance masuk ke sidecar `<nama>.meta.json`.
    try:
        from src.utils.provenance import build_meta, write_sidecar
        _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        _meta = build_meta(
            config_paths=[os.path.join(_root, "configs", "exp_001.yaml"), args.ckpt],
            dataset_dir=args.patches,
            seed=(ck.get("config") or {}).get("seed"),
            argv=sys.argv,
            extra={"split": args.split, "limit": args.limit, "n_patches": len(ds),
                   "ckpt_epoch": ck.get("epoch"), "params": n_params,
                   "metode": "evaluate_final.py"},
            repo_root=_root,
        )
        print(f"Meta: {write_sidecar(args.out, _meta)}")
    except Exception as exc:                 # jangan gagalkan evaluasi
        print(f"[peringatan] sidecar meta gagal ditulis: {exc}")

    print(f"\n=== {up} RESULTS ({len(ds)} patches, {elapsed:.0f}s) ===")
    print(f"{'Method':<10} {'PSNR (dB)':<18} {'SSIM':<18} {'MAE':<12}")
    print("-" * 58)
    for name in ("bicubic", "model"):
        r = res[name]
        print(f"{name:<10} {r['PSNR_mean']:>6.3f}±{r['PSNR_std']:<6.3f} "
              f"{r['SSIM_mean']:>6.4f}±{r['SSIM_std']:<6.4f} "
              f"{r['MAE_mean']:>7.5f}±{r['MAE_std']:<7.5f}")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
