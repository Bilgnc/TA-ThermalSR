"""Render peta Jawa bersih: land-mask dari DN, crop ke bbox daratan,
laut ditampilkan biru, daratan inferno dgn vmin/vmax persentil."""
import glob, os
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

npy_files = sorted(glob.glob("results/full_java/sr_*.npy"))
stack = np.stack([np.load(f) for f in npy_files])           # (20,H,W)
land = (stack > -9).any(axis=0)                              # union daratan
print(f"land coverage: {land.mean()*100:.2f}%")

ys, xs = np.where(land)
y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
print(f"bbox px: x {x0}..{x1}, y {y0}..{y1}")

tif = "dataset/raw/landsat_java/LC91160662024106LGN00_ST_B10.tif"
with rasterio.open(tif) as s:
    tr, crs = s.transform, s.crs
lon0 = tr.c + x0*4*tr.a;  lon1 = tr.c + x1*4*tr.a
lat1 = tr.f + y0*4*tr.e;  lat0 = tr.f + y1*4*tr.e
print(f"bbox geo: lon {lon0:.3f}..{lon1:.3f}  lat {lat0:.3f}..{lat1:.3f}")
print(f"Java seharusnya: lon 105.3..114.6  lat -8.7..-5.8  -> sanity check")

mosaic = np.nanmean(np.where(stack > -9, stack, np.nan), axis=0)
crop = mosaic[y0:y1, x0:x1]
landc = land[y0:y1, x0:x1]
vmin = float(np.nanpercentile(crop[landc], 2))
vmax = float(np.nanpercentile(crop[landc], 98))
print(f"color range: {vmin:.1f}..{vmax:.1f} C  crop shape {crop.shape}")

m = np.ma.masked_where(~landc, crop)
fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
ax.set_facecolor("#aec6d9")                                   # laut biru muda
im = ax.imshow(m, cmap="inferno", vmin=vmin, vmax=vmax,
               extent=(lon0, lon1, lat0, lat1), aspect="auto")
ax.set_title("Peta Suhu Permukaan Termal — Super-Resolution 4x Pulau Jawa\n"
             "(ResidualThermalSR, komposit 20 scene Landsat ST_B10, 985.286 patch)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Bujur Timur (°E)"); ax.set_ylabel("Lintang Selatan (°S)")
cb = plt.colorbar(im, ax=ax, label=f"Suhu (°C) — rentang {vmin:.0f}–{vmax:.0f}",
                  shrink=0.85)
out_png = "results/full_java/peta_java_sr.png"
fig.savefig(out_png, bbox_inches="tight", dpi=150)
plt.close(fig)
print("SAVED", out_png, os.path.getsize(out_png), "bytes")

scale = 64
new_tr = rasterio.Affine(tr.a*scale, 0, lon0, 0, tr.e*scale, lat1)
out_tif = "results/full_java/peta_java_sr.tif"
with rasterio.open(out_tif, "w", driver="GTiff", height=crop.shape[0],
                   width=crop.shape[1], count=1, dtype="float32", crs=crs,
                   transform=new_tr, compress="deflate") as dst:
    dst.write(crop.astype(np.float32), 1)
print("SAVED", out_tif, os.path.getsize(out_tif), "bytes")
