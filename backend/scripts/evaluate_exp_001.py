"""Evaluation script untuk eksperimen exp_001 — Thermal Image Super Resolution.

Pipeline:
1. Load config dari configs/exp_001.yaml
2. Load CachedThermalSRDataset (val split)
3. Load model dari checkpoint
4. Generate SR predictions
5. Hitung metrik: MAE, RMSE, PSNR, SSIM, R²
6. Bandingkan dengan baseline (nearest, bilinear, bicubic)
7. Simpan hasil ke results/

Usage:
    python backend/scripts/evaluate_exp_001.py
    python backend/scripts/evaluate_exp_001.py --checkpoint outputs/checkpoints/exp_001_best.pth
"""
import os
import sys
import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.cached_dataset import CachedThermalSRDataset
from src.models.residual_thermal_sr import ResidualThermalSR


def calculate_metrics(pred, target, data_range=1.0):
    """Hitung MAE, RMSE, PSNR, SSIM, R²."""
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    mae = float(np.mean(np.abs(pred - target)))
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))

    # PSNR
    mse = float(np.mean((pred - target) ** 2))
    if mse > 0:
        psnr = float(10 * np.log10(data_range ** 2 / mse))
    else:
        psnr = float("inf")

    # SSIM (simple implementation)
    mu_p = pred.mean()
    mu_t = target.mean()
    var_p = pred.var()
    var_t = target.var()
    cov_pt = ((pred - mu_p) * (target - mu_t)).mean()
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim = float(((2 * mu_p * mu_t + c1) * (2 * cov_pt + c2)) /
                 ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2)))

    # R²
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {"mae": mae, "rmse": rmse, "psnr": psnr, "ssim": ssim, "r2": r2}


def baseline_upsample(lr, target_shape, method="bicubic"):
    """Upsample LR ke target_shape menggunakan metode baseline."""
    from skimage.transform import resize
    if method == "nearest":
        order = 0
    elif method == "bilinear":
        order = 1
    elif method == "bicubic":
        order = 3
    else:
        order = 1
    return resize(lr, target_shape, order=order, preserve_range=True,
                  anti_aliasing=(order > 0))


def main():
    parser = argparse.ArgumentParser(description="Evaluate exp_001")
    parser.add_argument("--config", default="configs/exp_001.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Path ke checkpoint .pth (auto-detect best)")
    parser.add_argument("--data-dir", default="dataset/processed/patches")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=500,
                        help="Maksimum patch untuk evaluasi (default 500)")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("EVALUATION EXP_001 — Thermal Image Super Resolution")
    print("=" * 60)
    print(f"Split: {args.split}")
    print(f"Max samples: {args.max_samples}")
    print(f"Device: {device}")
    print()

    # Load dataset
    ds = CachedThermalSRDataset(
        root_dir=args.data_dir,
        split=args.split,
        use_era5=False,
        normalize=True,
        temp_min=config["data"]["temp_min"],
        temp_max=config["data"]["temp_max"],
    )
    print(f"Dataset: {len(ds)} patches")

    if len(ds) == 0:
        print("ERROR: Tidak ada patch. Jalankan preprocess_java_patches.py dulu.")
        sys.exit(1)

    # Subsample
    n_eval = min(args.max_samples, len(ds))
    indices = np.linspace(0, len(ds) - 1, n_eval, dtype=int)
    print(f"Evaluating: {n_eval} patches")

    # Find checkpoint
    ckpt_dir = config["training"]["checkpoint_dir"]
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        ckpt_path = os.path.join(ckpt_dir, "exp_001_best.pth")
    print(f"Checkpoint: {ckpt_path}")

    if not os.path.exists(ckpt_path):
        print(f"ERROR: Checkpoint tidak ditemukan: {ckpt_path}")
        sys.exit(1)

    # Load model
    model = ResidualThermalSR(
        in_channels=1,
        num_blocks=config["model"]["num_residual_blocks"],
        features=config["model"]["channels"],
        upscale_factor=config["model"]["upscale_factor"],
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    print()

    # Evaluate
    model_metrics = []
    baseline_metrics = {m: [] for m in ["nearest", "bilinear", "bicubic"]}

    print("Evaluating...")
    t0 = time.time()

    with torch.no_grad():
        for i, idx in enumerate(indices):
            batch = ds[idx]
            lr = batch["lr"].unsqueeze(0).to(device)
            hr = batch["hr"].squeeze(0).numpy()

            # Model prediction
            pred = model(lr).squeeze().cpu().numpy()

            # Model metrics
            m = calculate_metrics(pred, hr)
            model_metrics.append(m)

            # Baselines
            lr_np = lr.squeeze().cpu().numpy()
            for method in ["nearest", "bilinear", "bicubic"]:
                baseline = baseline_upsample(lr_np, hr.shape, method=method)
                bm = calculate_metrics(baseline, hr)
                baseline_metrics[method].append(bm)

            if (i + 1) % 100 == 0:
                elapsed = time.time() - t0
                print(f"  {i+1}/{n_eval} ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s")

    # Aggregate
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    def avg_metrics(metrics_list):
        return {k: float(np.mean([m[k] for m in metrics_list]))
                for k in ["mae", "rmse", "psnr", "ssim", "r2"]}

    model_avg = avg_metrics(model_metrics)
    print(f"\nModel (ResidualThermalSR):")
    print(f"  MAE:  {model_avg['mae']:.6f}")
    print(f"  RMSE: {model_avg['rmse']:.6f}")
    print(f"  PSNR: {model_avg['psnr']:.2f} dB")
    print(f"  SSIM: {model_avg['ssim']:.4f}")
    print(f"  R²:   {model_avg['r2']:.4f}")

    for method in ["nearest", "bilinear", "bicubic"]:
        avg = avg_metrics(baseline_metrics[method])
        print(f"\n{method.capitalize()}:")
        print(f"  MAE:  {avg['mae']:.6f}")
        print(f"  RMSE: {avg['rmse']:.6f}")
        print(f"  PSNR: {avg['psnr']:.2f} dB")
        print(f"  SSIM: {avg['ssim']:.4f}")
        print(f"  R²:   {avg['r2']:.4f}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "evaluation_exp_001.json")
    results = {
        "config": {
            "split": args.split,
            "n_samples": n_eval,
            "model_params": n_params,
            "upscale_factor": config["model"]["upscale_factor"],
        },
        "model": model_avg,
        "baselines": {m: avg_metrics(baseline_metrics[m])
                      for m in ["nearest", "bilinear", "bicubic"]},
        "elapsed_seconds": elapsed,
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {results_path}")


if __name__ == "__main__":
    main()
