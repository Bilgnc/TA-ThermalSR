"""Visual polos citra mentah SEBELUM masking, resolusi tinggi pada area sah.

Keluaran:
  results/figures/polos_scene_jawa_hi.png   — potongan area sah, warna termal
  results/figures/polos_scene_jawa_abu.png  — potongan area sah, grayscale
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.preprocessing import landsat_dn_to_celsius

SCENE = "dataset/raw/landsat_java/LC91230642023136LGN00_ST_B10.tif"
OUTDIR = "results/figures"
TEMP_MIN, TEMP_MAX = -10.0, 100.0


def ke_celsius(a, nodata):
    a = a.astype("float32")
    if nodata is not None:
        a[a == nodata] = np.nan
    a[a == 0] = np.nan                       # DN 0 = fill
    c = landsat_dn_to_celsius(a)
    c[(c < TEMP_MIN) | (c > TEMP_MAX)] = np.nan
    return c


def cari_bbox(path, max_dim=2200):
    """Bbox piksel sah, dikembalikan dalam koordinat piksel asli."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        s = max_dim / max(h, w)
        oh, ow = max(1, int(h * s)), max(1, int(w * s))
        a = ds.read(1, out_shape=(oh, ow), resampling=Resampling.average)
        c = ke_celsius(a, ds.nodata)
    ys, xs = np.where(np.isfinite(c))
    y0, y1 = int(ys.min() * h / oh), int((ys.max() + 1) * h / oh)
    x0, x1 = int(xs.min() * w / ow), int((xs.max() + 1) * w / ow)
    return y0, y1, x0, x1


def baca_window(path, bbox, out_w=1700):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    y0, y1, x0, x1 = bbox
    win = Window(x0, y0, x1 - x0, y1 - y0)
    s = out_w / win.width
    with rasterio.open(path) as ds:
        a = ds.read(1, window=win,
                    out_shape=(max(1, int(win.height * s)), out_w),
                    resampling=Resampling.average)
        return ke_celsius(a, ds.nodata)


def simpan(arr, path, cmap, vmin, vmax):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#000000")
    fig = plt.figure(figsize=(arr.shape[1] / 240, arr.shape[0] / 240), dpi=220)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(np.ma.masked_invalid(arr), cmap=cm, vmin=vmin, vmax=vmax,
              interpolation="nearest", aspect="auto")
    ax.set_axis_off()
    fig.savefig(path, dpi=220, facecolor="black")
    plt.close(fig)
    print("tersimpan:", path, "|", arr.shape[1], "x", arr.shape[0], "px")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    bbox = cari_bbox(SCENE)
    print("bbox asli (y0,y1,x0,x1):", bbox)
    jawa = baca_window(SCENE, bbox)
    print("crop: %dx%d | sah %.2f%% | suhu %.1f..%.1f °C"
          % (jawa.shape[1], jawa.shape[0], 100 * np.isfinite(jawa).mean(),
             np.nanmin(jawa), np.nanmax(jawa)))
    simpan(jawa, os.path.join(OUTDIR, "polos_scene_jawa_hi.png"), "inferno", 10, 40)
    simpan(jawa, os.path.join(OUTDIR, "polos_scene_jawa_abu.png"), "gray", 10, 40)


if __name__ == "__main__":
    main()