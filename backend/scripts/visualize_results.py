"""Generate visual comparison (LR, HR, Baseline, Model)."""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.dataset import ThermalSRDataset
from src.models.super_resolution import get_model
from src.models.baseline import bicubic_baseline
from src.evaluation.evaluator import calculate_metrics


def visualize_comparison(checkpoint_path: str, test_dir: str, sample_idx: int = 0):
    """Generate side-by-side comparison figure.

    Args:
        checkpoint_path: Model checkpoint
        test_dir: Test data directory
        sample_idx: Which test sample to visualize
    """
    # Load test sample
    test_ds = ThermalSRDataset(test_dir, scale=4)
    test_ds.hr_files = test_ds.hr_files[85:]  # Test split
    lr, hr = test_ds[sample_idx]

    # Model prediction
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with torch.no_grad():
        pred = model(lr.unsqueeze(0).to(device)).cpu()[0]

    # Baseline prediction
    lr_hwc = lr.numpy().transpose(1, 2, 0)
    hr_hwc = hr.numpy().transpose(1, 2, 0)
    pred_hwc = pred.numpy().transpose(1, 2, 0)
    bicubic_hwc = bicubic_baseline(lr_hwc, hr_hwc.shape[:2])

    # Metrics
    pred_metrics = calculate_metrics(pred_hwc, hr_hwc, methods=("psnr", "ssim"))
    bicubic_metrics = calculate_metrics(bicubic_hwc, hr_hwc, methods=("psnr", "ssim"))

    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    axes[0].imshow(lr_hwc)
    axes[0].set_title("Input (LR)", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(bicubic_hwc)
    axes[1].set_title(f"Bicubic\nPSNR={bicubic_metrics['PSNR']:.2f} dB | SSIM={bicubic_metrics['SSIM']:.3f}", fontsize=10)
    axes[1].axis("off")

    axes[2].imshow(pred_hwc)
    axes[2].set_title(f"SimpleUNet (Ours)\nPSNR={pred_metrics['PSNR']:.2f} dB | SSIM={pred_metrics['SSIM']:.3f}", fontsize=10)
    axes[2].axis("off")

    axes[3].imshow(hr_hwc)
    axes[3].set_title("Ground Truth (HR)", fontsize=12)
    axes[3].axis("off")

    plt.tight_layout()
    
    os.makedirs("results/figures", exist_ok=True)
    output_path = f"results/figures/comparison_sample_{sample_idx}.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved: {output_path}")
    plt.close()

    return output_path


if __name__ == "__main__":
    checkpoint = "results/checkpoints/exp_001/final_model.pth"
    test_dir = "data/raw/landsat_thermal"
    
    # Generate 3 samples
    for i in range(3):
        visualize_comparison(checkpoint, test_dir, sample_idx=i)
