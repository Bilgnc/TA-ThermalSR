"""Render mosaic HR dari .npy yang sudah ada (tanpa re-inference)."""
import glob, os
import numpy as np
import rasterio

LON0, LON1, LAT0, LAT1 = 105.0, 115.0, -9.0, -5.4
W = 8000
H = int(W * (LAT1 - LAT0) / (LON1 - LON0))  # 2880

canvas = np.full((H, W), np.nan, dtype=np.float32)
npy_files = sorted(glob.glob("results/full_java/sr_*.npy"))
for f in npy_files:
    name = os.path.splitext(os.path.basename(f))[0][3:]
    tif = f"dataset/raw/landsat_java/{name}.tif"
    if not os.path.exists(tif):
        print("  MISSING TIF:", name); continue
    pv = np.load(f)
    with rasterio.open(tif) as src:
        tr = src.transform
    res = 4 * abs(tr.a)
    lon0, lat1 = tr.c, tr.f
    lat0 = lat1 + tr.e * pv.shape[0] * 4
    x0 = int((lon0 - LON0) / (LON1 - LON0) * W)
    x1 = int((lon0 + res * pv.shape[1] - LON0) / (LON1 - LON0) * W)
    y0 = int((LAT1 - lat0) / (LAT1 - LAT0) * H)
    y1 = int((LAT1 - (lat0 - res * pv.shape[0])) / (LAT1 - LAT0) * H)
    x0c, y0c = max(x0, 0), max(y0, 0)
    x1c, y1c = min(x1, W), min(y1, H)
    crop = pv[y0c - y0:y1c - y0, x0c - x0:x1c - x0]
    if crop.shape != (y1c - y0c, x1c - x0c):
        print("  SKIP (shape)", name, crop.shape, (y1c-y0c, x1c-x0c)); continue
    canvas[y0c:y1c, x0c:x1c] = crop
    print(f"  placed {name}: rows {y0}-{y1}, cols {x0}-{x1}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(16, 5.76), dpi=120)
im = ax.imshow(canvas, cmap="inferno", vmin=15, vmax=45,
               extent=(LON0, LON1, LAT0, LAT1), aspect="auto")
ax.set_title("Peta Suhu Permukaan Hasil Super-Resolution 4x — Pulau Jawa (20 scene Landsat ST_B10, ResidualThermalSR)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Bujur Timur (°E)", fontsize=11)
ax.set_ylabel("Lintang Selatan (°S)", fontsize=11)
cb = plt.colorbar(im, ax=ax, label="Suhu (°C)", shrink=0.85)
cb.ax.tick_params(labelsize=10)
out = "results/full_java/mosaic_full_java_HR.png"
fig.savefig(out, bbox_inches="tight", dpi=120)
plt.close(fig)
print("SAVED", out, os.path.getsize(out), "bytes")
