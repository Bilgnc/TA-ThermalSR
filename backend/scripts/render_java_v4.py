"""Render peta Jawa v4: mask garis pantai Natural Earth, crop tight ke pulau
utama (komponen terbesar), stretch 18-48 C, coastline tipis, sumbu geografis.
Output: peta_java_sr_v4.png (+ GeoTIFF).
"""
import glob, os, json
import numpy as np
import rasterio
from rasterio.features import rasterize
import scipy.ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = r"C:\Users\bilal\AppData\Local\hermes\cache\scratch"
LAND_JSON = os.path.join(SCRATCH, "ne_10m_land.geojson")

npy_files = sorted(glob.glob("results/full_java/sr_*.npy"))
stack = np.stack([np.load(f) for f in npy_files])          # (20,H,W)
data = np.nanmean(np.where(stack > -9, stack, np.nan), axis=0)
H, W = data.shape
tr = rasterio.Affine(0.00107796, 0, 105.0, 0, -0.00107796, -5.4)

geojson = json.load(open(LAND_JSON))
shapes = [(f["geometry"], 1) for f in geojson["features"]]
ne = rasterize(shapes, out_shape=(H, W), transform=tr, fill=0,
               all_touched=True, dtype="uint8") > 0

valid = np.isfinite(data)
land = ne & valid                                   # daratan sejati + ada data
print(f"land px: {land.sum():,} ({land.mean()*100:.1f}% canvas)")

lab, n = ndi.label(land)                            # komponen terbesar = Jawa
main = land if n <= 1 else (lab == (np.argmax(ndi.sum(land, lab, range(1, n+1))) + 1))
print(f"main island: {main.sum():,} px ({100*main.sum()/max(land.sum(),1):.0f}% land)")

ys, xs = np.where(main)
marg = 40
y0, y1 = max(ys.min()-marg, 0), min(ys.max()+marg, H)
x0, x1 = max(xs.min()-marg, 0), min(xs.max()+marg, W)
print(f"crop: rows {y0}-{y1} ({y1-y0}), cols {x0}-{x1} ({x1-x0})")

m = np.where(main, data, np.nan)[y0:y1, x0:x1]
mainc = main[y0:y1, x0:x1]
v = m[mainc & np.isfinite(m)]
print(f"land px: {v.size:,}  stretch: {np.nanpercentile(v,2):.1f}-{np.nanpercentile(v,98):.1f} C")

fig, ax = plt.subplots(figsize=(16, 5.2), dpi=150)
ax.set_facecolor("#8fb4c6")
ext = (tr.c+x0*tr.a, tr.c+x1*tr.a, tr.f+y1*tr.e, tr.f+y0*tr.e)
im = ax.imshow(m, cmap="inferno", vmin=18, vmax=48, extent=ext, aspect="equal")
edge = mainc & ~ndi.binary_erosion(mainc, iterations=2)
ax.contour(edge.astype(int), levels=[0.5], colors="white", linewidths=0.6)
ax.set_title("Peta Suhu Permukaan Termal — Pulau Jawa (ResidualThermalSR 4x)\n"
             "Komposit 20 scene Landsat ST_B10, 985.286 patch | garis pantai Natural Earth",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Bujur Timur (°E)", fontsize=11)
ax.set_ylabel("Lintang Selatan (°S)", fontsize=11)
cb = fig.colorbar(im, ax=ax, label="Suhu (°C) [18–48]", shrink=0.85)
cb.ax.tick_params(labelsize=10)
out_png = "results/full_java/peta_java_sr_v4.png"
fig.savefig(out_png, bbox_inches="tight", dpi=150)
plt.close(fig)
print("SAVED", out_png, os.path.getsize(out_png), "bytes")

crop_tr = rasterio.Affine(tr.a, 0, tr.c+x0*tr.a, 0, tr.e, tr.f+y0*tr.e)
out_tif = "results/full_java/peta_java_sr_v4.tif"
with rasterio.open(out_tif, "w", driver="GTiff", height=m.shape[0],
                   width=m.shape[1], count=1, dtype="float32", crs="EPSG:4326",
                   transform=crop_tr, compress="deflate", nodata=-9999.0) as dst:
    dst.write(np.where(np.isfinite(m), m, -9999.0).astype(np.float32), 1)
print("SAVED", out_tif, os.path.getsize(out_tif), "bytes")
