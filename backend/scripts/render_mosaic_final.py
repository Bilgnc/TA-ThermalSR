"""Mosaic komposit: semua scene bounds Jawa identik (top-left sejajar),
rata-rata 20 .npy -> 1 peta termal Pulau Jawa. Tidak perlu re-inference."""
import glob, os
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LON0, LON1, LAT0, LAT1 = 105.0, 115.0, -9.0, -5.4
W = 8000
H = int(W * (LAT1 - LAT0) / (LON1 - LON0))

npy_files = sorted(glob.glob("results/full_java/sr_*.npy"))
print(f"scene: {len(npy_files)}")
stack = np.stack([np.load(f) for f in npy_files])   # (20,3371,9276)
print("stack:", stack.shape)
valid = ~np.isnan(stack)
print(f"coverage data: {valid.mean()*100:.1f}%  range: "
      f"{np.nanmin(stack):.1f}..{np.nanmax(stack):.1f} C")
mosaic = np.nanmean(stack, axis=0)

fig, ax = plt.subplots(figsize=(16, 5.76), dpi=120)
im = ax.imshow(mosaic, cmap="inferno", vmin=15, vmax=45,
               extent=(LON0, LON1, LAT0, LAT1), aspect="auto")
ax.set_title("Peta Suhu Permukaan Termal Super-Resolution 4x — Pulau Jawa\n"
             "(Komposit rata-rata 20 scene Landsat ST_B10, ResidualThermalSR, 985.286 patch)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Bujur Timur (°E)", fontsize=11)
ax.set_ylabel("Lintang Selatan (°S)", fontsize=11)
cb = plt.colorbar(im, ax=ax, label="Suhu (°C)", shrink=0.85)
cb.ax.tick_params(labelsize=10)
out = "results/full_java/mosaic_full_java_HR.png"
fig.savefig(out, bbox_inches="tight", dpi=120)
plt.close(fig)
print("SAVED", out, os.path.getsize(out), "bytes")

# GeoTIFF komposit (bonus, buat laporan/arsip)
with rasterio.open("dataset/raw/landsat_java/LC91160662024106LGN00_ST_B10.tif") as s:
    tr, crs = s.transform, s.crs
tf = rasterio.Affine(tr.a * 64, 0, tr.c, 0, tr.e * 64, tr.f)
out_tif = "results/full_java/mosaic_full_java_HR.tif"
with rasterio.open(out_tif, "w", driver="GTiff", height=H, width=W,
                   count=1, dtype="float32", crs=crs, transform=tf,
                   compress="deflate") as dst:
    dst.write(mosaic.astype(np.float32), 1)
print("SAVED", out_tif, os.path.getsize(out_tif), "bytes")
