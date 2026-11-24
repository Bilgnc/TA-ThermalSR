"""Render peta Jawa v3: crop tight ke bbox daratan + stretch persentil
+ garis pantai tipis. Output: peta_java_sr_v3.png (+ GeoTIFF)."""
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
stack = np.stack([np.load(f) for f in npy_files])
data = np.nanmean(np.where(stack > -9, stack, np.nan), axis=0)
H, W = data.shape

tr = rasterio.Affine(0.00107796, 0, 105.0, 0, -0.00107796, -5.4)

geojson = json.load(open(LAND_JSON))
shapes = [(f["geometry"], 1) for f in geojson["features"]]
land_mask = rasterize(shapes, out_shape=(H, W), transform=tr,
                      fill=0, all_touched=True, dtype="uint8") > 0
print(f"land frac (NE): {land_mask.mean()*100:.1f}%")

m = np.where(land_mask, data, np.nan)

# ---- crop tight ke bbox daratan (+30 px margin) ----
ys, xs = np.where(land_mask)
y0, y1 = max(ys.min() - 30, 0), min(ys.max() + 30, H)
x0, x1 = max(xs.min() - 30, 0), min(xs.max() + 30, W)
m = m[y0:y1, x0:x1]
land_mask = land_mask[y0:y1, x0:x1]
print(f"cropped: {m.shape}")

valid = m[land_mask & np.isfinite(m)]
p2, p98 = np.nanpercentile(valid, (2, 98))
print(f"stretch: {p2:.1f}..{p98:.1f} C, land px: {valid.size:,}")

fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
ax.set_facecolor("#8fb4c6")
im = ax.imshow(m, cmap="inferno", vmin=p2, vmax=p98,
               extent=(tr.c + x0 * tr.a, tr.c + x1 * tr.a,
                       tr.f + y1 * tr.e, tr.f + y0 * tr.e),
               aspect="auto")
edge = land_mask & ~ndi.binary_erosion(land_mask, iterations=2)
ax.contour(edge.astype(int), levels=[0.5], colors="white", linewidths=0.5)
ax.set_title("Peta Suhu Permukaan Termal — Pulau Jawa (ResidualThermalSR 4x)\n"
             "Komposit 20 scene Landsat ST_B10, 985.286 patch — garis pantai Natural Earth",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Bujur Timur (°E)"); ax.set_ylabel("Lintang Selatan (°S)")
cb = plt.colorbar(im, ax=ax, label=f"Suhu (°C)  [{p2:.0f}–{p98:.0f}]", shrink=0.85)

out_png = "results/full_java/peta_java_sr_v3.png"
fig.savefig(out_png, bbox_inches="tight", dpi=150)
plt.close(fig)
print("SAVED", out_png, os.path.getsize(out_png), "bytes")

crop_tr = rasterio.Affine(tr.a, 0, tr.c + x0 * tr.a, 0, tr.e, tr.f + y0 * tr.e)
out_tif = "results/full_java/peta_java_sr_v3.tif"
with rasterio.open(out_tif, "w", driver="GTiff", height=m.shape[0],
                   width=m.shape[1], count=1, dtype="float32", crs="EPSG:4326",
                   transform=crop_tr, compress="deflate") as dst:
    dst.write(m.astype(np.float32), 1)
print("SAVED", out_tif, os.path.getsize(out_tif), "bytes")
