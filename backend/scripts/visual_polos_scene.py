"""Visual polos citra mentah SEBELUM masking apa pun (tanpa judul, tanpa colorbar).

Keluaran:
  results/figures/polos_scene_penuh.png   — seluruh raster seperti tersimpan
  results/figures/polos_scene_jawa.png    — dipotong ke bbox piksel sah
  results/figures/polos_scene_abu.png     — versi grayscale area Jawa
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


def baca(path, max_dim):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        s = max_dim / max(h, w)
        oh, ow = max(1, int(h * s)), max(1, int(w * s))
        a = ds.read(1, out_shape=(oh, ow), resampling=Resampling.average).astype("float32")
        nod = ds.nodata
    if nod is not None:
        a[a == nod] = np.nan
    a[a == 0] = np.nan                      # DN 0 = fill
    c = landsat_dn_to_celsius(a)
    return c


def simpan(arr, path, cmap, vmin, vmax, bad="#000000"):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(bad)
    fig = plt.figure(figsize=(arr.shape[1] / 200, arr.shape[0] / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.ma.masked_invalid(arr), cmap=cm, vmin=vmin, vmax=vmax,
              interpolation="nearest", aspect="auto")
    ax.set_axis_off()
    fig.savefig(path, dpi=200, facecolor=bad)
    plt.close(fig)
    print("tersimpan:", path, "|", arr.shape[1], "x", arr.shape[0], "px")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    penuh = baca(SCENE, 2600)
    sah = np.isfinite(penuh)
    print("penuh: %dx%d | piksel sah %.2f%% | suhu %.1f..%.1f °C"
          % (penuh.shape[1], penuh.shape[0], 100 * sah.mean(),
             np.nanmin(penuh), np.nanmax(penuh)))
    simpan(penuh, os.path.join(OUTDIR, "polos_scene_penuh.png"), "inferno", 5, 45)

    ys, xs = np.where(sah)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    jawa = penuh[y0:y1, x0:x1]
    print("crop Jawa: %dx%d" % (jawa.shape[1], jawa.shape[0]))
    simpan(jawa, os.path.join(OUTDIR, "polos_scene_jawa.png"), "inferno", 10, 40)
    simpan(jawa, os.path.join(OUTDIR, "polos_scene_abu.png"), "gray", 10, 40, bad="#000000")


if __name__ == "__main__":
    main()