"""Render peta Jawa v5 — RGB compositing langsung (numpy + PIL).
Menghindari bug matplotlib: contour tanpa extent memakai koordinat piksel,
memperluas data-limits ke 0..9000 sehingga raster imshow tersesak/hilang
(gejala yang sama didiagnosis ChatGPT: PNG biru-putih, raster tak tampil).

v5: daratan inferno (18-48C) via LUT, laut biru, garis pantai putih 3px,
colorbar + judul di-render PIL. Deterministik, verifikasi pixel langsung.
"""
import glob, os, json
import numpy as np
import rasterio
from rasterio.features import rasterize
import scipy.ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# --- lokasi dataset Natural Earth: cari lokal dulu, baru scratch, baru unduh ---
NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
          "master/geojson/ne_10m_land.geojson")
_PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CANDIDATES = [
    os.environ.get("NE_LAND_JSON", ""),
    os.path.join(_PROJ, "dataset", "metadata", "ne_10m_land.geojson"),
    os.path.join(_PROJ, "dataset", "raw", "geo", "ne_10m_land.geojson"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "hermes", "cache",
                 "scratch", "ne_10m_land.geojson"),
]


def _resolve_land_json():
    for c in _CANDIDATES:
        if c and os.path.exists(c):
            return c
    dst = os.path.join(_PROJ, "dataset", "metadata", "ne_10m_land.geojson")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"ne_10m_land.geojson tidak ditemukan — unduh ke {dst}")
    import urllib.request
    urllib.request.urlretrieve(NE_URL, dst)
    return dst


LAND_JSON = _resolve_land_json()

# --- parameter bisa di-override dari CLI (GUI memanggil script ini) ---
import argparse
_ap = argparse.ArgumentParser(description="Render peta SR Pulau Jawa (20 scene komposit)")
_ap.add_argument("--version", type=int, default=10, help="suffix versi output (vN)")
_ap.add_argument("--min-temp", type=float, default=8.0, help="VMIN skala warna (°C)")
_ap.add_argument("--max-temp", type=float, default=48.0, help="VMAX skala warna (°C)")
_ap.add_argument("--outlier-low", type=float, default=6.0,
                 help="< nilai ini dianggap awan/kabut dingin -> diinterpolasi")
_ap.add_argument("--outlier-high", type=float, default=65.0,
                 help="> nilai ini dianggap mustahil -> diinterpolasi")
_ap.add_argument("--overwrite", action="store_true",
                 help="timpa versi yang sama (default: naikkan versi otomatis)")
_a = _ap.parse_args()
VERSION = _a.version
VMIN, VMAX = _a.min_temp, _a.max_temp
OUTLIER_LOW, OUTLIER_HIGH = _a.outlier_low, _a.outlier_high

# jangan menimpa hasil lama tanpa disengaja: naikkan versi sampai kosong
_png_tpl = "results/full_java/peta_java_sr_v{}.png"
if not _a.overwrite:
    while os.path.exists(_png_tpl.format(VERSION)):
        VERSION += 1
print(f"render -> v{VERSION}  (VMIN={VMIN} VMAX={VMAX} "
      f"outlier<{OUTLIER_LOW}/>{OUTLIER_HIGH})")

npy_files = sorted(glob.glob("results/full_java/sr_*.npy"))
stack = np.stack([np.load(f) for f in npy_files])                 # (20,H,W) float32
masked = np.where(stack > -9, stack, np.nan)
del stack
# rata-rata hanya di piksel yang punya data (hindari warning nanmean empty-slice)
cnt = np.isfinite(masked).sum(axis=0)
data = np.where(cnt > 0, np.nansum(masked, axis=0) / np.maximum(cnt, 1), np.nan)
del masked, cnt
# isi hole (gap antar-scene / awan / outlier fisis) dgn nearest-valid neighbor
from scipy.ndimage import distance_transform_edt
bad = (~np.isfinite(data) | (data < OUTLIER_LOW)
       | (data > OUTLIER_HIGH))   # <OUTLIER_LOW = cloud-cold, >OUTLIER_HIGH = mustahil
n_bad = int(bad.sum())
if n_bad:
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    data = data[tuple(idx)]
    print(f"interpolated {n_bad:,} px ({100*n_bad/data.size:.2f}%) "
          f"<- NaN/gap + outlier <{OUTLIER_LOW:.0f}C/>"
          f"{OUTLIER_HIGH:.0f}C")
H, W = data.shape
tr = rasterio.Affine(0.00107796, 0, 105.0, 0, -0.00107796, -5.4)

geojson = json.load(open(LAND_JSON))
shapes = [(f["geometry"], 1) for f in geojson["features"]]
ne = rasterize(shapes, out_shape=(H, W), transform=tr, fill=0,
               all_touched=True, dtype="uint8") > 0

land = ne & np.isfinite(data)
lab, n = ndi.label(land)
if n <= 1:
    main = land
else:
    sizes = ndi.sum(land, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:2] + 1     # 2 terbesar = Jawa + Madura (study area)
    main = (lab == keep[0]) | (lab == keep[1])
print(f"components {n}, kept: {sorted(keep.tolist())}")

ys, xs = np.where(main)
marg = 40
y0, y1 = max(ys.min() - marg, 0), min(ys.max() + marg, H)
x0, x1 = max(xs.min() - marg, 0), min(xs.max() + marg, W)
mainc = main[y0:y1, x0:x1]
m = np.where(mainc, data[y0:y1, x0:x1], np.nan)
print(f"crop {m.shape}, land px {mainc.sum():,} ({mainc.mean()*100:.1f}% crop)")

# ---- LUT inferno 8..48C ----
norm = mcolors.Normalize(VMIN, VMAX)
lut = cm.inferno(norm(np.linspace(VMIN, VMAX, 256)))[:, :3]       # (256,3) 0..1
fin = np.isfinite(m)                       # NaN (luar daratan) tidak di-cast ke int
idx = np.zeros(m.shape, dtype=np.uint8)
idx[fin] = np.clip(((m[fin] - VMIN) / (VMAX - VMIN) * 255).round(), 0, 255).astype(np.uint8)
rgb = (lut[idx] * 255).astype(np.uint8)
ocean = np.array([168, 196, 220], np.uint8)
rgb[~mainc] = ocean

# ---- garis pantai putih (ring 3px) ----
edge = mainc & ~ndi.binary_erosion(mainc, iterations=3)
rgb[edge] = [255, 255, 255]
print(f"coastline px: {edge.sum():,} ({edge.mean()*100:.2f}%)")

# ---- komposisi PIL: judul + peta + colorbar ----
h, w = rgb.shape[:2]
FONT_T = "C:/Windows/Fonts/arialbd.ttf"
FONT_N = "C:/Windows/Fonts/arial.ttf"
title = "Peta Suhu Permukaan Termal — Pulau Jawa (ResidualThermalSR 4x)"
sub = "Komposit 20 scene Landsat ST_B10 | gap & outlier <6°C/>65°C (awan-kabut & mustahil) diinterpolasi | rentang 8–48°C | garis pantai Natural Earth"
ft_t = ImageFont.truetype(FONT_T, 170) if os.path.exists(FONT_T) else ImageFont.load_default()
ft_s = ImageFont.truetype(FONT_N, 112) if os.path.exists(FONT_N) else ImageFont.load_default()
ft_l = ImageFont.truetype(FONT_N, 120) if os.path.exists(FONT_N) else ImageFont.load_default()
d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
t_w = max(d.textlength(title, font=ft_t), d.textlength(sub, font=ft_s))
MARG = 24
pad = 4
bw = 1500
cb_h = 110
canvas_w = max(w + 2 * MARG + 170, int(t_w) + 2 * MARG, bw + 240)
title_h = 170 + 18 + 112 + 34
cb_row_h = cb_h + 240
canvas_h = pad + title_h + h + cb_row_h + pad
canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
draw.text(((canvas_w - draw.textlength(title, font=ft_t)) / 2, pad), title, font=ft_t, fill=(20, 20, 20))
draw.text(((canvas_w - draw.textlength(sub, font=ft_s)) / 2, pad + 130), sub, font=ft_s, fill=(70, 70, 70))
map_img = Image.fromarray(rgb, "RGB")
canvas.paste(map_img, (MARG, pad + title_h))
# ---- sumbu geografis: tick °E (bawah) & °S (kanan) ----
LON0, LON1 = tr.c + x0 * tr.a, tr.c + x1 * tr.a      # 105.17 .. 114.67
LAT0, LAT1 = tr.f + y1 * tr.e, tr.f + y0 * tr.e      # -8.82 .. -5.84
ft_tk = ImageFont.truetype(FONT_N, 96) if os.path.exists(FONT_N) else ImageFont.load_default()
ybase = pad + title_h + h
for k in range(8):                                   # lon ticks
    t = LON0 + (LON1 - LON0) * k / 7
    xpx = MARG + k * (w - 1) / 7
    lab = f"{t:.1f}°E" if k < 7 else f"{t:.2f}°E"
    _lx = xpx - 15
    if k == 7:
        _lx = min(_lx, MARG + w - 130)   # label terakhir jangan terpotong
    draw.text((_lx, ybase + 8), lab, font=ft_tk, fill=(40, 40, 40))
draw.text((MARG + w / 2 - 60, ybase + 34), "Bujur Timur (°E)", font=ft_l, fill=(30, 30, 30))
for k in range(5):                                   # lat ticks
    t = -LAT1 + (LAT1 - LAT0) * k / 4
    ypx = pad + title_h + h * k / 4
    lab = f"{abs(t):.1f}°S"
    draw.text((MARG + w + 12, ypx - 10), lab, font=ft_tk, fill=(40, 40, 40))
draw.text((MARG + w + 12, ybase + 6), "Lintang", font=ft_l, fill=(30, 30, 30))
draw.text((MARG + w + 12, ybase + 36), "Selatan (°S)", font=ft_l, fill=(30, 30, 30))
# ---- colorbar PIL: gradien + label ----
x0cb = (canvas_w - bw) // 2
ycb = ybase + 150
for i in range(bw):
    t = VMIN + (VMAX - VMIN) * i / (bw - 1)
    c = tuple((np.array(cm.inferno(norm(t))[:3]) * 255).astype(int))
    draw.rectangle([x0cb + i, ycb, x0cb + i + 1, ycb + cb_h], fill=c)
for tv, tx in [(VMIN, 0), (33, bw / 2), (VMAX, bw)]:
    draw.text((x0cb + tx - 30, ycb + cb_h + 12), f"{tv:.0f}", font=ImageFont.truetype(FONT_N, 150) if os.path.exists(FONT_N) else ft_l, fill=(20, 20, 20))
draw.text((x0cb + bw + 20, ycb + 10), "Suhu (°C)", font=ImageFont.truetype(FONT_N, 150) if os.path.exists(FONT_N) else ft_l, fill=(20, 20, 20))

out_png = _png_tpl.format(VERSION)
canvas.save(out_png, dpi=(150, 150))
print("SAVED", out_png, os.path.getsize(out_png), "bytes", canvas.size)

# ---- GeoTIFF (sama seperti v5) ----
crop_tr = rasterio.Affine(tr.a, 0, tr.c + x0 * tr.a, 0, tr.e, tr.f + y0 * tr.e)
out_tif = out_png[:-4] + ".tif"
with rasterio.open(out_tif, "w", driver="GTiff", height=m.shape[0],
                   width=m.shape[1], count=1, dtype="float32", crs="EPSG:4326",
                   transform=crop_tr, compress="deflate", nodata=-9999.0) as dst:
    dst.write(np.where(np.isfinite(m), m, -9999.0).astype(np.float32), 1)
print("SAVED", out_tif, os.path.getsize(out_tif), "bytes")
