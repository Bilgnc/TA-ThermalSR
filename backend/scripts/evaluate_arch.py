"""Evaluasi satu arsitektur pada split val penuh (protokol sama dengan evaluate_final.py).

Output: results/metrics/final_results_<arch>_val_full.json

    python backend/scripts/evaluate_arch.py --arch espcn
    python backend/scripts/evaluate_arch.py --arch residual --ckpt outputs/checkpoints/best_model.pth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset  # noqa: E402
from src.evaluation.evaluator import calculate_metrics  # noqa: E402
from src.models.comparison_models import build_comparison_model  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402


def build_from_ckpt(arch: str, ckpt: dict):
    cfg = ckpt.get("config", {}).get("model", {})
    scale = cfg.get("upscale_factor", 4)
    feat = cfg.get("channels", 64)
    blocks = cfg.get("num_residual_blocks", 8)
    if arch == "residual":
        m = ResidualThermalSR(in_channels=1, num_blocks=blocks, features=feat,
                              upscale_factor=scale)
    else:
        m = build_comparison_model(arch, in_channels=1, features=feat,
                                   upscale_factor=scale)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--ckpt", default=None,
                    help="Default: outputs/checkpoints/cmp_<arch>/best_model.pth")
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-dir", default="dataset/processed/patches")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Uji cepat N patch pertama")
    ap.add_argument("--packed", default=None,
                    help="Folder dataset terpak (pack_dataset.py) sebagai pengganti --data-dir.")
    ap.add_argument("--dump-per-patch", default=None,
                    help="Simpan metrik per patch ke .npz (audit distribusi)")
    args = ap.parse_args()

    ckpt_path = args.ckpt or os.path.join("outputs", "checkpoints",
                                          f"cmp_{args.arch}", "best_model.pth")
    out_path = args.out or os.path.join("results", "metrics",
                                        f"final_results_{args.arch}_val_full.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    model = build_from_ckpt(args.arch, ck)
    model.load_state_dict(sd)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"arch={args.arch} ckpt={ckpt_path} epoch={ck.get('epoch')} "
          f"params={n_params:,} device={device}", flush=True)

    if args.packed:
        from src.data.cached_dataset import PackedPatchDataset
        ds = PackedPatchDataset(args.packed, split=args.split, normalize=True,
                                temp_min=-10.0, temp_max=100.0)
    else:
        ds = CachedThermalSRDataset(args.data_dir, split=args.split, use_era5=False,
                                    normalize=True, temp_min=-10.0, temp_max=100.0)
    if args.limit:
        ds.patches = ds.patches[: args.limit]
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"patches={len(ds):,}", flush=True)

    agg = {name: {"PSNR": [], "SSIM": [], "MAE": []} for name in ("model", "bicubic")}
    t0 = time.time()
    with torch.no_grad():
        for b in loader:
            lr, hr = b["lr"].to(device), b["hr"].to(device)
            pred = model(lr)
            base = torch.nn.functional.interpolate(
                lr, scale_factor=4, mode="bicubic", align_corners=False)
            for name, out in (("model", pred), ("bicubic", base)):
                p, h = out.cpu().numpy(), hr.cpu().numpy()
                msk = b.get("mask") if isinstance(b, dict) else None
                for i in range(p.shape[0]):
                    vm_i = msk[i, 0].numpy() if msk is not None else None
                    m = calculate_metrics(p[i, 0], h[i, 0],
                                          methods=("psnr", "ssim", "mae"),
                                          data_range=1.0, valid_mask=vm_i)
                    for k in m:
                        agg[name][k].append(m[k])
    elapsed = time.time() - t0

    # Agregasi tahan inf (sama dengan evaluate_final.py): pada dataset bicubic
    # sebagian patch konstan membuat bicubic mereproduksi HR persis (PSNR inf),
    # dan satu nilai inf merusak mean/std seluruh patch.
    res = {}
    for name, d in agg.items():
        res[name] = {}
        for k, v in d.items():
            arr = np.asarray(v, dtype=np.float64)
            finit = np.isfinite(arr)
            res[name][f"{k}_mean"] = float(np.mean(arr[finit])) if finit.any() else float("nan")
            res[name][f"{k}_std"] = float(np.std(arr[finit])) if finit.any() else float("nan")
            res[name][f"{k}_median"] = float(np.median(arr[finit])) if finit.any() else float("nan")
            res[name][f"{k}_n_nonfinite"] = int((~finit).sum())
    if args.dump_per_patch:
        simpan = {f"{n}__{k}": np.asarray(v, dtype=np.float64)
                  for n, d in agg.items() for k, v in d.items()}
        # PackedPatchDataset punya .names; dataset disk punya .patches
        _nama = (ds.names if hasattr(ds, "names")
                 else [p.get("name", str(i)) for i, p in enumerate(ds.patches)])
        simpan["nama"] = np.asarray(_nama, dtype=object)
        np.savez_compressed(args.dump_per_patch, **simpan)
        print(f"per-patch disimpan: {args.dump_per_patch}")
    res["_meta"] = {
        "arch": args.arch,
        "checkpoint": ckpt_path,
        "ckpt_epoch": ck.get("epoch"),
        "split": args.split,
        "n_patches": len(ds),
        "params": n_params,
        "device": device,
        "elapsed_s": round(elapsed, 1),
        "config": ck.get("config", {}).get("model", {}),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    # Sidecar provenance (sama dengan evaluate_final.py): commit, seed, hash config,
    # sidik jari dataset. JSON metrik tidak diubah.
    try:
        from src.utils.provenance import build_meta, write_sidecar
        _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        _meta = build_meta(
            config_paths=[os.path.join(_root, "configs", "exp_001.yaml"), ckpt_path],
            dataset_dir=args.data_dir,
            seed=(ck.get("config") or {}).get("seed"),
            argv=sys.argv,
            extra={"arch": args.arch, "split": args.split, "limit": args.limit,
                   "n_patches": len(ds), "ckpt_epoch": ck.get("epoch"),
                   "params": n_params, "metode": "evaluate_arch.py"},
            repo_root=_root,
        )
        print(f"meta: {write_sidecar(out_path, _meta)}")
    except Exception as exc:
        print(f"[peringatan] sidecar gagal: {exc}")

    gain = res["model"]["PSNR_mean"] - res["bicubic"]["PSNR_mean"]
    print(f"\n{args.arch}: PSNR model {res['model']['PSNR_mean']:.2f} dB | "
          f"bicubic {res['bicubic']['PSNR_mean']:.2f} dB | gain {gain:+.2f} dB "
          f"({len(ds):,} patch, {elapsed:.0f}s)")
    print(f"SSIM {res['model']['SSIM_mean']:.4f} | MAE {res['model']['MAE_mean']:.5f}")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()