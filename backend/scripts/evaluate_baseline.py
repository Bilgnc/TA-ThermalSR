"""Run baseline evaluation (nearest-neighbor, bicubic) on test set."""
import os
import sys
import glob
import numpy as np
import torch
from pathlib import Path

# Ensure repo root is importable when run as a script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.dataset import ThermalSRDataset
from src.models.baseline import nearest_neighbor_baseline, bicubic_baseline
from src.evaluation.evaluator import calculate_metrics


def evaluate_baseline(test_dir: str, scale: int = 4):
    """Evaluate both baselines on test set.

    Args:
        test_dir: Directory with HR tiles
        scale: Downscaling factor
    """
    # Load test dataset
    test_ds = ThermalSRDataset(test_dir, scale=scale)

    nn_metrics = {"PSNR": [], "SSIM": [], "MAE": []}
    bc_metrics = {"PSNR": [], "SSIM": [], "MAE": []}

    for i in range(len(test_ds)):
        lr, hr = test_ds[i]
        # lr: (3, H, W), hr: (3, H, W)

        lr_hwc = np.transpose(lr.numpy(), (1, 2, 0))
        hr_hwc = np.transpose(hr.numpy(), (1, 2, 0))

        # Nearest neighbor baseline
        nn_out = nearest_neighbor_baseline(lr_hwc, hr_hwc.shape[:2])
        nn_m = calculate_metrics(nn_out, hr_hwc, methods=("psnr", "ssim", "mae"))
        for k in nn_metrics:
            nn_metrics[k].append(nn_m[k])

        # Bicubic baseline
        bc_out = bicubic_baseline(lr_hwc, hr_hwc.shape[:2])
        bc_m = calculate_metrics(bc_out, hr_hwc, methods=("psnr", "ssim", "mae"))
        for k in bc_metrics:
            bc_metrics[k].append(bc_m[k])

    # Aggregate
    results = {}
    for name, metrics in [("nearest_neighbor", nn_metrics), ("bicubic", bc_metrics)]:
        results[name] = {
            "PSNR_mean": float(np.mean(metrics["PSNR"])),
            "PSNR_std": float(np.std(metrics["PSNR"])),
            "SSIM_mean": float(np.mean(metrics["SSIM"])),
            "SSIM_std": float(np.std(metrics["SSIM"])),
            "MAE_mean": float(np.mean(metrics["MAE"])),
            "MAE_std": float(np.std(metrics["MAE"])),
        }

    # Save results
    os.makedirs("results/metrics", exist_ok=True)
    import json
    with open("results/metrics/baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=== BASELINE RESULTS ===")
    for name, m in results.items():
        print(f"\n{name}:")
        print(f"  PSNR: {m['PSNR_mean']:.4f} ± {m['PSNR_std']:.4f} dB")
        print(f"  SSIM: {m['SSIM_mean']:.4f} ± {m['SSIM_std']:.4f}")
        print(f"  MAE:  {m['MAE_mean']:.4f} ± {m['MAE_std']:.4f}")

    return results


if __name__ == "__main__":
    evaluate_baseline("data/raw/landsat_thermal", scale=4)