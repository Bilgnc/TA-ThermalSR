"""Evaluasi model pada dataset EE (exp_002) — model vs baseline bicubic.

Berbeda dari `evaluate_final.py`, skrip ini membaca rentang normalisasi
(`temp_min`/`temp_max`) **dari config** yang dipakai saat training, bukan nilai
hard-coded. Normalisasi yang tidak cocok (mis. latih -10…90 tetapi evaluasi
-10…100) membuat metrik salah tanpa error — kejadian ini nyata pada eksperimen
exp_002 (2026-11-17).

Metrik dihitung hanya pada piksel yang lolos mask valid (LST dalam rentang fisik),
memakai `src.evaluation.evaluator.calculate_metrics`.

Contoh:
    .venv/Scripts/python.exe backend/scripts/evaluate_ee_patches.py \
        --config configs/exp_002.yaml --split test \
        --ckpt outputs/checkpoints/exp_002/best_model.pth \
        --out results/exp_002/eval_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset  # noqa: E402
from src.evaluation.evaluator import calculate_metrics  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402


def _agg(values: list[float]) -> dict:
    """Agregasi tahan nilai tak hingga (patch konstan → PSNR = inf)."""
    arr = np.asarray(values, dtype=np.float64)
    fin = np.isfinite(arr)
    out: dict = {"n": int(arr.size), "n_nonfinite": int((~fin).sum())}
    if fin.any():
        out.update({
            "mean": float(np.mean(arr[fin])),
            "std": float(np.std(arr[fin])),
            "median": float(np.median(arr[fin])),
            "min": float(np.min(arr[fin])),
            "max": float(np.max(arr[fin])),
        })
    else:
        out.update({"mean": float("nan"), "std": float("nan"), "median": float("nan"),
                    "min": float("nan"), "max": float("nan")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_002.yaml")
    ap.add_argument("--data-dir", default=None, help="default: data.patches_dir pada config")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="outputs/checkpoints/exp_002/best_model.pth")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="batasi jumlah patch")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--arch", default="residual",
                    choices=["residual", "espcn", "vdsr", "edsr"],
                    help="arsitektur model; 'residual' = ResidualThermalSR (model utama)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dump-per-patch", default=None, metavar="NPZ",
                    help="Simpan metrik per patch (psnr/ssim/mae untuk setiap metode) "
                         "ke berkas .npz. Dipakai untuk membandingkan beberapa seed "
                         "dengan metode yang sama, termasuk menghitung win-rate.")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    data_dir = args.data_dir or cfg["data"]["patches_dir"]
    tmin = float(cfg["data"]["temp_min"])
    tmax = float(cfg["data"]["temp_max"])
    out = args.out or os.path.join(cfg.get("evaluation", {}).get("results_dir", "results/exp_002"),
                                   f"eval_{args.split}.json")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck["model_state_dict"]
    mcfg = (ck.get("config") or {}).get("model", {})
    if args.arch == "residual":
        model = ResidualThermalSR(
            in_channels=sd["head.weight"].shape[1],
            num_blocks=mcfg.get("num_residual_blocks", cfg["model"]["num_residual_blocks"]),
            features=mcfg.get("channels", cfg["model"]["channels"]),
            upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
        )
    else:
        from src.models.comparison_models import build_comparison_model
        model = build_comparison_model(
            args.arch,
            in_channels=1,
            features=mcfg.get("channels", cfg["model"]["channels"]),
            upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
        )
    model.load_state_dict(sd)
    model.to(device).eval()
    scale = int(getattr(model, "upscale_factor"))

    ds = CachedThermalSRDataset(data_dir, split=args.split, use_era5=False, normalize=True,
                                temp_min=tmin, temp_max=tmax)
    if args.limit:
        ds.patches = ds.patches[: args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print("=" * 70)
    print("EVALUASI DATASET EE (exp_002)")
    print("=" * 70)
    print(f"config   : {args.config}")
    print(f"data     : {data_dir} [{args.split}]")
    print(f"ckpt     : {args.ckpt} (epoch {ck.get('epoch')})")
    print(f"norm     : [{tmin}, {tmax}] °C  | device: {device} | patch: {len(ds)}")
    print()

    scores = {name: {"psnr": [], "ssim": [], "mae": []}
              for name in ("nearest", "bilinear", "bicubic", "model")}
    n_masked_px = 0
    t0 = time.time()

    with torch.no_grad():
        for batch in loader:
            lr = batch["lr"].to(device)
            hr = batch["hr"].to(device)
            pred = model(lr)
            outs = {
                "nearest": torch.nn.functional.interpolate(
                    lr, scale_factor=scale, mode="nearest"),
                "bilinear": torch.nn.functional.interpolate(
                    lr, scale_factor=scale, mode="bilinear", align_corners=False),
                "bicubic": torch.nn.functional.interpolate(
                    lr, scale_factor=scale, mode="bicubic", align_corners=False),
                "model": pred,
            }
            h_np = hr.cpu().numpy()
            np_outs = {k: v.cpu().numpy() for k, v in outs.items()}
            msk = batch.get("mask")
            for i in range(h_np.shape[0]):
                vm = msk[i, 0].numpy() if msk is not None else None
                if vm is not None:
                    n_masked_px += int((~vm.astype(bool)).sum())
                for name, arr in np_outs.items():
                    m = calculate_metrics(arr[i, 0], h_np[i, 0],
                                          methods=("psnr", "ssim", "mae"),
                                          data_range=1.0, valid_mask=vm)
                    for k in scores[name]:
                        scores[name][k].append(m[k.upper()])

    elapsed = time.time() - t0
    result: dict = {name: {f"{k}_stats": _agg(v) for k, v in d.items()}
                    for name, d in scores.items()}
    result["_meta"] = {
        "config": args.config, "data_dir": data_dir, "split": args.split,
        "ckpt": args.ckpt, "ckpt_epoch": ck.get("epoch"),
        "normalization": {"temp_min": tmin, "temp_max": tmax},
        "n_patches": len(ds), "masked_pixels_total": n_masked_px,
        "params": int(sum(p.numel() for p in model.parameters())),
        "device": str(device), "elapsed_s": round(elapsed, 1),
        "data_range": 1.0,
    }
    d_psnr = result["model"]["psnr_stats"]["mean"] - result["bicubic"]["psnr_stats"]["mean"]
    d_ssim = result["model"]["ssim_stats"]["mean"] - result["bicubic"]["ssim_stats"]["mean"]
    result["comparison"] = {
        "delta_psnr": d_psnr,
        "delta_ssim": d_ssim,
        "delta_psnr_vs_nearest": (result["model"]["psnr_stats"]["mean"]
                                  - result["nearest"]["psnr_stats"]["mean"]),
        "delta_psnr_vs_bilinear": (result["model"]["psnr_stats"]["mean"]
                                   - result["bilinear"]["psnr_stats"]["mean"]),
        "baseline_terbaik": max(("nearest", "bilinear", "bicubic"),
                                key=lambda k: result[k]["psnr_stats"]["mean"]),
    }

    print(f"{'metode':10s} {'PSNR (dB)':>12s} {'SSIM':>10s} {'MAE':>10s}")
    for name in ("nearest", "bilinear", "bicubic", "model"):
        s = result[name]
        print(f"{name:10s} {s['psnr_stats']['mean']:12.4f} {s['ssim_stats']['mean']:10.4f} "
              f"{s['mae_stats']['mean']:10.6f}")
    print(f"\nΔ PSNR model − bicubic  = {d_psnr:+.4f} dB | Δ SSIM = {d_ssim:+.5f}")
    print(f"Δ PSNR model − nearest  = {result['comparison']['delta_psnr_vs_nearest']:+.4f} dB")
    print(f"Δ PSNR model − bilinear = {result['comparison']['delta_psnr_vs_bilinear']:+.4f} dB")
    print(f"patch: {len(ds)} | piksel dimask: {n_masked_px:,} | {elapsed:.1f}s")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nJSON: {out}")

    if args.dump_per_patch:
        import numpy as np
        os.makedirs(os.path.dirname(args.dump_per_patch) or ".", exist_ok=True)
        isi: dict[str, "np.ndarray"] = {}
        for nama, d in scores.items():
            for kunci, nilai in d.items():
                isi[f"{nama}_{kunci}"] = np.asarray(nilai, dtype=np.float64)
        np.savez_compressed(args.dump_per_patch, **isi)
        print(f"per-patch NPZ: {args.dump_per_patch} "
              f"({len(scores['model']['psnr'])} patch × {len(scores)} metode)")


if __name__ == "__main__":
    main()