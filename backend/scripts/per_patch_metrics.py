"""Hitung metrik per patch untuk satu checkpoint (model vs bicubic).

Dipakai oleh GUI hasil (`frontend/app_hasil_ee.py`) untuk mengurutkan patch
terbaik/terburuk, dan untuk analisis distribusi di laporan.

Output: results/<exp>/per_patch_<split>.npz berisi
    nama, psnr_model, psnr_bicubic, ssim_model, ssim_bicubic, mae_model, mae_bicubic,
    valid_frac  (fraksi piksel yang lolos mask)

Contoh:
    .venv/Scripts/python.exe backend/scripts/per_patch_metrics.py \
        --config configs/exp_002.yaml --split test \
        --ckpt outputs/checkpoints/exp_002/best_model.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset  # noqa: E402
from src.evaluation.evaluator import calculate_metrics  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/exp_002.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    exp_id = cfg["experiment"]["id"]
    ckpt = args.ckpt or os.path.join(cfg["training"]["checkpoint_dir"], "best_model.pth")
    out = args.out or os.path.join(cfg.get("evaluation", {}).get("results_dir", f"results/{exp_id}"),
                                   f"per_patch_{args.split}.npz")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location="cpu")
    mcfg = (ck.get("config") or {}).get("model", {})
    model = ResidualThermalSR(
        in_channels=ck["model_state_dict"]["head.weight"].shape[1],
        num_blocks=mcfg.get("num_residual_blocks", cfg["model"]["num_residual_blocks"]),
        features=mcfg.get("channels", cfg["model"]["channels"]),
        upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
    )
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()

    ds = CachedThermalSRDataset(cfg["data"]["patches_dir"], split=args.split, use_era5=False,
                                normalize=True, temp_min=float(cfg["data"]["temp_min"]),
                                temp_max=float(cfg["data"]["temp_max"]))
    if args.limit:
        ds.patches = ds.patches[: args.limit]
    names = [p["name"] for p in ds.patches]
    print(f"{exp_id} [{args.split}] {len(ds)} patch | ckpt epoch {ck.get('epoch')} | {device}")

    cols = {k: [] for k in ("psnr_model", "psnr_bicubic", "ssim_model", "ssim_bicubic",
                            "mae_model", "mae_bicubic", "valid_frac")}
    for i in range(len(ds)):
        batch = ds[i]
        lr = batch["lr"][None].to(device)
        hr = batch["hr"]
        with torch.no_grad():
            pred = model(lr)[0].cpu().numpy()
            base = torch.nn.functional.interpolate(
                lr, scale_factor=model.upscale_factor, mode="bicubic",
                align_corners=False)[0, 0].cpu().numpy()
        h = hr[0].numpy()
        vm = batch["mask"][0].numpy().astype(bool) if "mask" in batch else None
        m = calculate_metrics(pred[0], h, methods=("psnr", "ssim", "mae"),
                              data_range=1.0, valid_mask=vm)
        b = calculate_metrics(base, h, methods=("psnr", "ssim", "mae"),
                              data_range=1.0, valid_mask=vm)
        cols["psnr_model"].append(m["PSNR"])
        cols["psnr_bicubic"].append(b["PSNR"])
        cols["ssim_model"].append(m["SSIM"])
        cols["ssim_bicubic"].append(b["SSIM"])
        cols["mae_model"].append(m["MAE"])
        cols["mae_bicubic"].append(b["MAE"])
        cols["valid_frac"].append(float(vm.mean()) if vm is not None else 1.0)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(ds)}")

    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}
    arrays["nama"] = np.asarray(names, dtype=object)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, **arrays)

    fin = np.isfinite(arrays["psnr_model"]) & np.isfinite(arrays["psnr_bicubic"])
    d = arrays["psnr_model"][fin] - arrays["psnr_bicubic"][fin]
    print(f"PSNR model {arrays['psnr_model'][fin].mean():.3f} ± {arrays['psnr_model'][fin].std():.3f}"
          f" | bicubic {arrays['psnr_bicubic'][fin].mean():.3f}")
    print(f"ΔPSNR per patch: mean {d.mean():+.3f} dB | median {np.median(d):+.3f} | "
          f"menang {int((d > 0).sum())}/{d.size} patch ({(d > 0).mean()*100:.1f}%)")
    print(f"JSON/NPZ: {out}")


if __name__ == "__main__":
    main()