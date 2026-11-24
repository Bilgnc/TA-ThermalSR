"""Evaluate trained model on test set and compare with baseline."""
import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.dataset import ThermalSRDataset
from src.models.super_resolution import get_model
from src.evaluation.evaluator import calculate_metrics


def evaluate_model(checkpoint_path: str, test_dir: str, scale: int = 4):
    """Evaluate trained model on test set.

    Args:
        checkpoint_path: Path to model checkpoint
        test_dir: Test data directory
        scale: Upscale factor
    """
    # Load test set (last 15 tiles)
    test_ds = ThermalSRDataset(test_dir, scale=scale)
    test_ds.hr_files = test_ds.hr_files[85:]  # Test split
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    print(f"Test samples: {len(test_ds)}")

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    metrics = {"PSNR": [], "SSIM": [], "MAE": []}

    with torch.no_grad():
        for lr, hr in test_loader:
            lr, hr = lr.to(device), hr.to(device)
            pred = model(lr)

            # CHW -> HWC for metrics
            pred_np = pred.cpu().numpy()[0].transpose(1, 2, 0)
            hr_np = hr.cpu().numpy()[0].transpose(1, 2, 0)

            m = calculate_metrics(pred_np, hr_np, methods=("psnr", "ssim", "mae"))
            for k in metrics:
                metrics[k].append(m[k])

    # Aggregate
    results = {
        "PSNR_mean": float(np.mean(metrics["PSNR"])),
        "PSNR_std": float(np.std(metrics["PSNR"])),
        "SSIM_mean": float(np.mean(metrics["SSIM"])),
        "SSIM_std": float(np.std(metrics["SSIM"])),
        "MAE_mean": float(np.mean(metrics["MAE"])),
        "MAE_std": float(np.std(metrics["MAE"])),
    }

    return results


def main():
    checkpoint = "results/checkpoints/exp_001/final_model.pth"
    test_dir = "data/raw/landsat_thermal"

    print("=== MODEL EVALUATION ===")
    model_results = evaluate_model(checkpoint, test_dir)

    # Load baseline results
    with open("results/metrics/baseline_results.json") as f:
        baseline_results = json.load(f)

    # Compare
    print("\n=== COMPARISON ===")
    print(f"\n{'Method':<20} {'PSNR (dB)':<15} {'SSIM':<15} {'MAE':<15}")
    print("-" * 65)

    for name, res in baseline_results.items():
        print(f"{name:<20} {res['PSNR_mean']:>6.4f}±{res['PSNR_std']:<6.4f} "
              f"{res['SSIM_mean']:>6.4f}±{res['SSIM_std']:<6.4f} "
              f"{res['MAE_mean']:>6.4f}±{res['MAE_std']:<6.4f}")

    print(f"{'SimpleUNet (ours)':<20} {model_results['PSNR_mean']:>6.4f}±{model_results['PSNR_std']:<6.4f} "
          f"{model_results['SSIM_mean']:>6.4f}±{model_results['SSIM_std']:<6.4f} "
          f"{model_results['MAE_mean']:>6.4f}±{model_results['MAE_std']:<6.4f}")

    # Save
    all_results = {
        "baseline": baseline_results,
        "model": model_results
    }
    with open("results/metrics/final_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to results/metrics/final_results.json")


if __name__ == "__main__":
    main()
