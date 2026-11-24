"""Render peta Jawa v2: land-mask presisi dari Natural Earth coastline
(georeferensi sejati), stretch termal persentil, overlay garis pantai.
Output: peta_java_sr_v2.png (+ GeoTIFF).
"""
import glob, os, json
import numpy as np
import rasterio
from rasterio.features import rasterize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = r"C:\Users\bilal\AppData\Local\hermes\cache\scratch"
LAND_JSON = os.path.join(SCRATCH, "ne_10m_land.geojson")

npy_files = sorted(glob.glob("results/full_java/sr_*.npy"))
stack = np.stack([np.load(f) for f in npy_files])          # (20, H, W)
data = np.nanmean(np.where(stack > -9, stack, np.nan), axis=0)
H, W = data.shape
print(f"composite: {H}x{W}")

# geotransform komposit = 4x res LR
tr = rasterio.Affine(0.00107796, 0, 105.0, 0, -0.00107796, -5.4)

# ---- Natural Earth land mask (rasterize ke grid komposit) ----
geojson = json.load(open(LAND_JSON))
shapes = []
for f in geojson["features"]:
    g = f["geometry"]
    shapes.append((g, 1))
land_mask = rasterize(
    shapes, out_shape=(H, W), transform=tr,
    fill=0, all_touched=True, dtype="uint8") > 0
print(f"land frac (NE): {land_mask.mean()*100:.1f}%")

# komposit hanya di daratan
m = np.where(land_mask, data, np.nan)

# ---- stats ----
valid = m[land_mask & np.isfinite(m)]
p2, p98 = np.nanpercentile(valid, (2, 98))
print(f"stretch: {p2:.1f}..{p98:.1f} C, land px: {valid.size:,}")

# ---- render ----
fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
ax.set_facecolor("#9fc3d9")                                   # laut
im = ax.imshow(m, cmap="inferno", vmin=p2, vmax=p98,
               extent=(tr.c, tr.c + W * tr.a, tr.f + H * tr.e, tr.f),
               aspect="auto")
# overlay coastline (rasterize edge = land, plot outline)
import scipy.ndimage as ndi
edge = land_mask & ~ndi.binary_erosion(land_mask, iterations=2)
ax.contour(edge.astype(int), levels=[0.5], colors="white", linewidths=0.6)
ax.set_title("Peta Suhu Permukaan Termal — Pulau Jawa (ResidualThermalSR 4x)\n"
             "Komposit 20 scene Landsat ST_B10, 985.286 patch — garis pantai Natural Earth",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Bujur Timur (°E)"); ax.set_ylabel("Lintang Selatan (°S)")
cb = plt.colorbar(im, ax=ax, label=f"Suhu (°C)  [{p2:.0f}–{p98:.0f}]", shrink=0.85)
out_png = "results/full_java/peta_java_sr_v2.png"
fig.savefig(out_png, bbox_inches="tight", dpi=150)
plt.close(fig)
print("SAVED", out_png, os.path.getsize(out_png), "bytes")

out_tif = "results/full_java/peta_java_sr_v2.tif"
with rasterio.open(out_tif, "w", driver="GTiff", height=H, width=W, count=1,
                   dtype="float32", crs="EPSG:4326", transform=tr,
                   compress="deflate") as dst:
    dst.write(m.astype(np.float32), 1)
print("SAVED", out_tif, os.path.getsize(out_tif), "bytes")
