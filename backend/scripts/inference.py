#!/usr/bin/env python
"""
Inference script untuk Thermal Image Super Resolution.

Memuat checkpoint model terlatih dan melakukan super-resolution
pada citra termal input (Landsat ST_B10 atau GeoTIFF umum).

Usage:
    python backend/scripts/inference.py --input path/to/input.tif --checkpoint outputs/checkpoints/best_model.pth
    python backend/scripts/inference.py --input path/to/input.tif --checkpoint outputs/checkpoints/best_model.pth --output results/sr_output.png
    python backend/scripts/inference.py --input path/to/input.tif --checkpoint outputs/checkpoints/best_model.pth --visualize
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

# Add backend src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.preprocessing import landsat_dn_to_celsius
from models.residual_thermal_sr import ResidualThermalSR, build_model

# Normalization constants (must match config: temp_min=-10.0, temp_max=90.0)
TEMP_MIN = -10.0
TEMP_MAX = 90.0


def load_thermal_tif(tif_path: str) -> np.ndarray:
    """Load GeoTIFF thermal image and convert to Celsius."""
    import rasterio

    with rasterio.open(tif_path) as src:
        dn = src.read(1).astype(np.float32)
        transform = src.transform
        crs = src.crs

    # Convert DN to Celsius
    temp_c = landsat_dn_to_celsius(dn)

    # NoData = 0.0
    mask = (dn <= 0) | np.isnan(dn)
    temp_c[mask] = 0.0

    return temp_c, transform, crs


def normalize_temp(temp_c: np.ndarray) -> np.ndarray:
    """Normalize temperature to [0, 1] range."""
    norm = (temp_c - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)
    norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32)


def denormalize_temp(norm: np.ndarray) -> np.ndarray:
    """Denormalize from [0, 1] back to Celsius."""
    return norm * (TEMP_MAX - TEMP_MIN) + TEMP_MIN


def split_into_patches(
    image: np.ndarray, patch_size: int = 24, stride: int = 24
) -> tuple:
    """
    Split large image into overlapping patches for processing.

    Returns:
        patches: list of (row, col, patch_data) tuples
        n_rows, n_cols: grid dimensions
    """
    h, w = image.shape
    patches = []
    row = 0
    while row + patch_size <= h:
        col = 0
        while col + patch_size <= w:
            patch = image[row : row + patch_size, col : col + patch_size]
            patches.append((row, col, patch))
            col += stride
        # Handle right edge
        if col < w:
            patch = image[row : row + patch_size, w - patch_size : w]
            patches.append((row, w - patch_size, patch))
        row += stride

    # Handle bottom edge
    if row < h:
        col = 0
        while col + patch_size <= w:
            patch = image[h - patch_size : h, col : col + patch_size]
            patches.append((h - patch_size, col, patch))
            col += stride
        if col < w:
            patch = image[h - patch_size : h, w - patch_size : w]
            patches.append((h - patch_size, w - patch_size, patch))

    n_rows = (h + patch_size - 1) // patch_size
    n_cols = (w + patch_size - 1) // patch_size
    return patches, n_rows, n_cols


def merge_patches(
    patches: list, n_rows: int, n_cols: int, hr_patch_size: int = 96
) -> np.ndarray:
    """Merge SR patches back into full image."""
    # Determine output size
    max_row = max(p[0] for p in patches)
    max_col = max(p[1] for p in patches)
    out_h = max_row + hr_patch_size
    out_w = max_col + hr_patch_size

    output = np.zeros((out_h, out_w), dtype=np.float32)
    count = np.zeros((out_h, out_w), dtype=np.float32)

    for row, col, patch in patches:
        output[row : row + hr_patch_size, col : col + hr_patch_size] += patch
        count[row : row + hr_patch_size, col : col + hr_patch_size] += 1

    count[count == 0] = 1
    output /= count
    return output


def run_inference(
    input_path: str,
    checkpoint_path: str,
    output_path: str = None,
    visualize: bool = False,
    device: str = None,
):
    """
    Run super-resolution inference on a thermal image.

    Args:
        input_path: Path to input GeoTIFF (Landsat ST_B10)
        checkpoint_path: Path to model checkpoint
        output_path: Path to save output (optional)
        visualize: If True, save visualization PNG
        device: 'cuda' or 'cpu' (auto-detect if None)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    upscale_factor = 4
    model = ResidualThermalSR(
        in_channels=1,
        num_blocks=8,
        features=64,
        upscale_factor=upscale_factor,
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: ResidualThermalSR ({total_params:,} parameters)")

    # Load input image
    print(f"\nLoading input: {input_path}...")
    temp_c, transform, crs = load_thermal_tif(input_path)
    print(f"Input shape: {temp_c.shape}")
    print(f"Temperature range: {temp_c[temp_c > 0].min():.2f}–{temp_c[temp_c > 0].max():.2f} °C")
    print(f"Valid pixels: {(temp_c > 0).sum()}/{temp_c.size} ({100*(temp_c > 0).mean():.1f}%)")

    # Normalize
    norm = normalize_temp(temp_c)

    # Split into patches
    lr_patch_size = 24
    hr_patch_size = lr_patch_size * upscale_factor
    patches, n_rows, n_cols = split_into_patches(norm, lr_patch_size, lr_patch_size)
    print(f"\nPatches: {len(patches)} ({n_rows}×{n_cols} grid)")

    # Process patches in batches
    batch_size = 16
    sr_patches = []
    t0 = time.time()

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch = patches[i : i + batch_size]
            batch_tensors = torch.stack(
                [torch.from_numpy(p[2][None, :, :]) for p in batch]
            ).to(device)

            outputs = model(batch_tensors)
            outputs = outputs.squeeze(1).cpu().numpy()

            for j, (row, col, _) in enumerate(batch):
                sr_patches.append((row * upscale_factor, col * upscale_factor, outputs[j]))

            if (i // batch_size) % 10 == 0:
                elapsed = time.time() - t0
                done = i + batch_size
                rate = done / max(elapsed, 0.001)
                remaining = (len(patches) - done) / max(rate, 0.001)
                print(f"  [{done}/{len(patches)}] {elapsed:.1f}s elapsed, ~{remaining:.0f}s remaining")

    elapsed = time.time() - t0
    print(f"\nInference complete: {len(patches)} patches in {elapsed:.1f}s ({len(patches)/max(elapsed,0.001):.1f} patches/s)")

    # Merge patches
    sr_image = merge_patches(sr_patches, n_rows, n_cols, hr_patch_size)
    print(f"Output shape: {sr_image.shape}")

    # Denormalize
    sr_temp = denormalize_temp(sr_image)

    # Apply NoData mask from original (upsampled)
    from scipy.ndimage import zoom

    nodata_mask = temp_c <= 0
    # Upsample mask to SR resolution
    zoom_factors = (sr_temp.shape[0] / temp_c.shape[0], sr_temp.shape[1] / temp_c.shape[1])
    sr_nodata = zoom(nodata_mask.astype(np.float32), zoom_factors, order=0) > 0.5
    sr_temp[sr_nodata] = 0.0

    valid = sr_temp[sr_temp > 0]
    if len(valid) > 0:
        print(f"SR temperature range: {valid.min():.2f}–{valid.max():.2f} °C (mean: {valid.mean():.2f} °C)")

    # Save output
    if output_path:
        # Save as GeoTIFF
        import rasterio
        from rasterio.transform import from_origin

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Compute new transform (higher resolution)
        pixel_size = transform.a / upscale_factor
        new_transform = from_origin(
            transform.c, transform.f, pixel_size, abs(transform.e)
        )

        tif_path = output_path.replace(".png", ".tif") if output_path.endswith(".png") else output_path
        if not tif_path.endswith(".tif"):
            tif_path = tif_path + ".tif"

        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=sr_temp.shape[0],
            width=sr_temp.shape[1],
            count=1,
            dtype="float32",
            crs=crs,
            transform=new_transform,
        ) as dst:
            dst.write(sr_temp.astype(np.float32), 1)
        print(f"\nSaved GeoTIFF: {tif_path}")

    # Visualize
    if visualize or (output_path and output_path.endswith(".png")):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        png_path = output_path if output_path.endswith(".png") else output_path.replace(".tif", ".png")
        if not png_path.endswith(".png"):
            png_path = png_path + ".png"

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Original (LR)
        ax = axes[0]
        im0 = ax.imshow(temp_c, cmap="inferno", vmin=15, vmax=45)
        ax.set_title(f"Input (LR) — {temp_c.shape[0]}×{temp_c.shape[1]}")
        ax.axis("off")
        plt.colorbar(im0, ax=ax, label="°C", shrink=0.8)

        # SR output
        ax = axes[1]
        im1 = ax.imshow(sr_temp, cmap="inferno", vmin=15, vmax=45)
        ax.set_title(f"SR Output — {sr_temp.shape[0]}×{sr_temp.shape[1]}")
        ax.axis("off")
        plt.colorbar(im1, ax=ax, label="°C", shrink=0.8)

        # Difference
        ax = axes[2]
        # Upsample LR for comparison
        lr_up = zoom(temp_c, zoom_factors, order=1)
        diff = sr_temp - lr_up
        diff[sr_nodata] = 0
        im2 = ax.imshow(diff, cmap="RdBu_r", vmin=-5, vmax=5)
        ax.set_title("Difference (SR − LR bicubic)")
        ax.axis("off")
        plt.colorbar(im2, ax=ax, label="°C", shrink=0.8)

        plt.suptitle("Thermal Image Super Resolution", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(png_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization: {png_path}")
        plt.close()

    print("\n✅ Inference selesai!")
    return sr_temp


def main():
    parser = argparse.ArgumentParser(
        description="Thermal Image Super Resolution Inference"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Path to input GeoTIFF (Landsat ST_B10)"
    )
    parser.add_argument(
        "--checkpoint", "-c", required=True, help="Path to model checkpoint (.pth)"
    )
    parser.add_argument(
        "--output", "-o", default=None, help="Output path (.tif or .png)"
    )
    parser.add_argument(
        "--visualize", "-v", action="store_true", help="Save visualization PNG"
    )
    parser.add_argument("--device", default=None, help="Device (cuda/cpu)")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    run_inference(
        input_path=args.input,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        visualize=args.visualize,
        device=args.device,
    )


if __name__ == "__main__":
    main()
