#!/usr/bin/env python
"""run_prototype_v01.py - Complete prototype pipeline per HERMES_PROMPT.

HERMES_PROMPT Section 21 tasks (run in order):
STEP 2: Inspect both datasets programmatically -> DONE via inspect_datasets.py
STEP 3: Implement Landsat EDA
STEP 4: Implement ERA5 EDA (placeholder pending approval)
STEP 5: Implement synthetic degradation
STEP 6: Implement nearest-neighbor baseline
STEP 7: Implement bicubic baseline
STEP 8: Implement provisional Simple U-Net
STEP 9: Implement evaluator
STEP 10: Implement minimal training/inference pipeline
STEP 11: Implement GUI
STEP 12: Run COMPLETE END-TO-END PROTOTYPE

This script runs END-TO-END demo with real Landsat data.
"""
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# === STEP 3: Landsat EDA (full) ===
print("="*70)
print("STEP 3: Landsat EDA - PROTOTYPE v0.1")
print("="*70)

from src.data.landsat_thermal import (
    load_landsat_thermal,
    convert_to_temperature,
    create_valid_mask,
    get_statistics,
)
import numpy as np
import yaml
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

landsat_path = _PROJECT_ROOT / "dataset" / "raw" / "landsat" / "LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF"
output_dir = _PROJECT_ROOT / "outputs" / "eda" / "landsat"
os.makedirs(output_dir, exist_ok=True)

print(f"Loading: {landsat_path}")
raw_data, meta = load_landsat_thermal(str(landsat_path))
print(f"  DN shape={raw_data.shape}, dtype={raw_data.dtype}")

temp_c = convert_to_temperature(raw_data, meta, unit='celsius')
temp_k = convert_to_temperature(raw_data, meta, unit='kelvin')
valid_mask = create_valid_mask(temp_c, min_temp=-20, max_temp=60)

stats = get_statistics(temp_c, valid_mask)
valid_px = int(np.count_nonzero(valid_mask))
stats.update({
    "total_pixels": raw_data.size,
    "valid_pixels": valid_px,
    "valid_percentage": 100.0 * valid_px / raw_data.size,
    "nodata_pixels": int(np.count_nonzero(raw_data == meta.get('nodata'))) if meta.get('nodata') else 0,
})

print(f"  Valid: {valid_px:,} px ({stats['valid_percentage']:.2f}%)")
print(f"  Temp: {stats['min']:.2f} to {stats['max']:.2f} C")

# Save metadata
with open(output_dir / "metadata.json", 'w') as f:
    json.dump({"metadata": meta, "statistics": stats}, f, indent=2, default=str)

CONFIG = {"scale_factor": 4, "status": "PROTOTYPE_ONLY"}
with open(output_dir / "config.yaml", 'w') as f:
    yaml.dump(CONFIG, f, default_flow_style=False)

np.save(output_dir / "temperature_celsius.npy", temp_c)
np.save(output_dir / "valid_mask.npy", valid_mask)

# Visualizations
def save_fig(path):
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

# 1. raw ST_B10
plt.figure(figsize=(9, 7))
plt.imshow(raw_data, cmap='gray')
plt.colorbar(label='ST_B10 DN')
plt.title('Raw ST_B10 DN')
plt.xlabel('Col')
plt.ylabel('Row')
save_fig(output_dir / "01_raw_st_b10.png")

# 2. temperature
plt.figure(figsize=(9, 7))
plt.imshow(temp_c, cmap='RdYlBu_r')
plt.colorbar(label='C')
plt.title(f'Temperature (C) {stats["min"]:.1f}-{stats["max"]:.1f}')
plt.xlabel('Col')
plt.ylabel('Row')
save_fig(output_dir / "02_temperature_celsius.png")

# 3. valid mask
plt.figure(figsize=(9, 7))
plt.imshow(valid_mask, cmap='viridis')
plt.colorbar(label='Valid')
plt.title(f'Valid Mask ({valid_px:,} px)')
plt.xlabel('Col')
plt.ylabel('Row')
save_fig(output_dir / "03_valid_mask.png")

# 4. histogram
plt.figure(figsize=(9, 7))
vals = temp_c[valid_mask]
vals = vals[np.isfinite(vals)]
plt.hist(vals, bins=50, alpha=0.7, color='steelblue')
plt.xlabel('C')
plt.ylabel('Freq')
plt.title('Histogram (C)')
plt.grid(True, alpha=0.3)
save_fig(output_dir / "04_histogram.png")

# 5. combined
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
ax[0, 0].imshow(raw_data, cmap='gray')
ax[0, 0].set_title('Raw ST_B10 DN')
im = ax[0, 1].imshow(temp_c, cmap='RdYlBu_r')
plt.colorbar(im, ax=ax[0, 1])
ax[0, 1].set_title(f'Temp (C) {stats["min"]:.1f}-{stats["max"]:.1f}')
ax[1, 0].imshow(valid_mask, cmap='viridis')
ax[1, 0].set_title(f'Valid Mask ({valid_px:,} px)')
ax[1, 1].hist(vals, bins=50, alpha=0.7, color='red')
ax[1, 1].set_title('Histogram (C)')
plt.suptitle('Landsat EDA - PROTOTYPE v0.1 (single scene)')
plt.tight_layout()
save_fig(output_dir / "00_combined.png")

print(f"Outputs saved to: {output_dir}")

# === STEP 5: Synthetic degradation (baseline) ===
print("\n" + "="*70)
print("STEP 5: Synthetic Degradation (4x)")
print("="*70)

from skimage.transform import resize

scale = 4
# Handle NaN before resize to avoid propagation
temp_c_clean = np.nan_to_num(temp_c, nan=0.0)
h, w = temp_c_clean.shape[:2] if temp_c_clean.ndim == 2 else temp_c_clean.shape[:2]
if temp_c_clean.ndim == 2:
    temp_c_3c = np.stack([temp_c_clean]*3, axis=-1)
else:
    temp_c_3c = temp_c_clean.copy()
lr_h, lr_w = max(1, h//scale), max(1, w//scale)
# BUG FIX: Must include channel dimension (lr_h, lr_w, 3) not (lr_h, lr_w)
lr = resize(temp_c_3c, (lr_h, lr_w, 3), anti_aliasing=True, preserve_range=True)
lr_up = resize(lr, (h, w), anti_aliasing=False, preserve_range=True)
print(f"  HR: {h}x{w}, LR: {lr_h}x{lr_w}, upsampled: {lr_up.shape[:2]}")

# === STEP 6-7: Baselines (nearest/bicubic) ===
print("\n" + "="*70)
print("STEP 6-7: Baselines - Nearest & Bicubic")
print("="*70)

def nearest_neighbor(lr, target_size):
    return resize(lr, target_size, order=0, preserve_range=True, anti_aliasing=False)

def bicubic(lr, target_size):
    return resize(lr, target_size, order=3, preserve_range=True, anti_aliasing=False)

target_size = (h, w)
nn_result = nearest_neighbor(lr, target_size)
bc_result = bicubic(lr, target_size)
print("  Nearest-neighbor and bicubic upscaling complete.")

# === STEP 8: Simple U-Net (provisional) ===
print("\n" + "="*70)
print("STEP 8: Simple U-Net (provisional)")
print("="*70)

import torch
import torch.nn as nn
from src.models.super_resolution import get_model  # BUG FIX: use real architecture so checkpoint loads

model = get_model()
print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

# === STEP 10: Training/Inference (placeholder) ===
print("\n" + "="*70)
print("STEP 10: Simple U-Net Inference")
print("="*70)

# Check if checkpoint exists
ckpt_path = _PROJECT_ROOT / "results" / "checkpoints" / "exp_001" / "final_model.pth"
if ckpt_path.exists():
    print(f"  Loading checkpoint: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()
else:
    print(f"  No checkpoint found. Using untrained model (random init).")
    model.eval()

# Run inference on LR (128x128) → 128x128
lr_tensor = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float()  # [1,3,H,W]
with torch.no_grad():
    unet_out = model(lr_tensor)
unet_result = unet_out.squeeze(0).permute(1, 2, 0).numpy()  # [H,W,3]
# Upscale to match NN/BC output size (512x512)
unet_result = resize(unet_result, (h, w, 3), order=3, preserve_range=True, anti_aliasing=False)
print(f"  U-Net output (before upscale): {unet_out.shape}")
print(f"  U-Net output (after upscale): {unet_result.shape}")

# === STEP 9: Evaluator (PSNR/SSIM/MAE) ===
print("\n" + "="*70)
print("STEP 9: Evaluator (PSNR, SSIM, MAE)")
print("="*70)

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def psnr(hr, sr):
    return float(peak_signal_noise_ratio(hr, sr, data_range=1.0))

def ssim(hr, sr):
    return float(structural_similarity(hr, sr, channel_axis=-1, data_range=1.0))

def mae(hr, sr):
    return float(np.mean(np.abs(hr - sr)))

def normalize_shared_domain(reference, *predictions):
    """Normalize all arrays using shared min/max to avoid domain mismatch."""
    all_data = np.concatenate([reference.ravel()] + [p.ravel() for p in predictions])
    amin, amax = float(np.nanmin(all_data)), float(np.nanmax(all_data))
    
    def norm(arr):
        arr = arr.astype(np.float32)
        if amax > amin:
            return ((arr - amin) / (amax - amin)).clip(0, 1)
        return np.zeros_like(arr, dtype=np.float32)
    
    return norm(reference), [norm(p) for p in predictions]

hr_norm, preds_norm = normalize_shared_domain(temp_c_3c, nn_result, bc_result, unet_result)

results = {}
for name, pred_norm in zip(["nearest", "bicubic", "simple_unet"], preds_norm):
    results[name] = {
        "psnr": psnr(hr_norm, pred_norm),
        "ssim": ssim(hr_norm, pred_norm),
        "mae": mae(hr_norm, pred_norm),
    }

print("  Baseline comparison (normalized [0,1]):")
print("  Method         PSNR    SSIM    MAE")
for name, r in results.items():
    print(f"  {name:14} {r['psnr']:5.2f}  {r['ssim']:.3f}  {r['mae']:.4f}")

# Save metrics
metrics_path = _PROJECT_ROOT / "results" / "metrics" / "baseline_results.json"
os.makedirs(metrics_path.parent, exist_ok=True)
with open(metrics_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"  Metrics saved to: {metrics_path}")

# === STEP 12: End-to-end demo output ===
print("\n" + "="*70)
print("END-TO-END PROTOTYPE v0.1 - COMPLETE")
print("="*70)
print("\nOutputs:")
print(f"  EDA plots:      {output_dir}/")
print(f"  Metrics:        {metrics_path}")
print(f"  Temperature:    {output_dir}/temperature_celsius.npy")
print(f"  Valid mask:     {output_dir}/valid_mask.npy")

print("\nRun GUI demo:")
print("  streamlit run frontend/app_hasil_ee.py --server.port 8502   # GUI resmi (dataset EE)")
print("  (GUI lama dataset Landsat 9: frontend/app.py — LEGACY, jangan untuk angka Bab IV)")

print("\n" + "="*70)
print("PROTOTYPE v0.1 STATUS: READY FOR DEMO")
print("="*70)
