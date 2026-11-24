"""Visual hasil rebuild pilot dengan QA_PIXEL: mentah vs ter-mask vs patch tersisa.

Keluaran: results/figures/pilot_qa_rebuild.png
"""
import os
import sys
import glob

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from src.data.preprocessing import landsat_dn_to_celsius

RAW = "dataset/raw/landsat_java/LC91230642023136LGN00_ST_B10.tif"
MASKED = "dataset/raw/landsat_java/LC91230642023136LGN00_ST_B10_masked.tif"
QA = "dataset/raw/landsat_java/LC91230642023136LGN00_QA_PIXEL.tif"
PILOT = "dataset/processed/pilot_qa/train"
OUT = "results/figures/pilot_qa_rebuild.png"
TEMP_MIN, TEMP_MAX = -10.0, 100.0


def baca_window(path, bbox=None, out_w=1500, qa=False):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    with rasterio.open(path) as ds:
        if bbox is None:
            win = Window(0, 0, ds.width, ds.height)
        else:
            win = Window(bbox[2], bbox[0], bbox[3] - bbox[2], bbox[1] - bbox[0])
        s = out_w / win.width
        a = ds.read(1, window=win,
                    out_shape=(max(1, int(win.height * s)), int(win.width * s)),
                    resampling=Resampling.nearest if qa else Resampling.average)
        nod = ds.nodata
    if qa:
        return a
    a = a.astype("float32")
    if nod is not None:
        a[a == nod] = np.nan
    a[a == 0] = np.nan
    c = landsat_dn_to_celsius(a)
    c[(c < TEMP_MIN) | (c > TEMP_MAX)] = np.nan
    return c


def bbox_sah(path, max_dim=2000):
    c = baca_window(path, None, out_w=max_dim)
    ys, xs = np.where(np.isfinite(c))
    if ys.size == 0:
        raise SystemExit(f"{path}: tidak ada piksel sah")
    import rasterio
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
    oh, ow = c.shape
    return (int(ys.min() * h / oh), int((ys.max() + 1) * h / oh),
            int(xs.min() * w / ow), int((xs.max() + 1) * w / ow))


def main():
    bbox = bbox_sah(RAW)
    print("bbox:", bbox)

    raw = baca_window(RAW, bbox)
    msk = baca_window(MASKED, bbox)
    qa = baca_window(QA, bbox, qa=True)
    qa_cloud = ((qa & 31) != 0)

    fig = plt.figure(figsize=(14, 11.5), facecolor="white")
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.15], hspace=0.28, wspace=0.08)

    vmin, vmax = 15, 40
    cm = plt.get_cmap("inferno").copy()
    cm.set_bad("#d1d5db")

    axs_row0 = []
    for j, (img, judul) in enumerate(((raw, "(a) ST_B10 mentah — awan masih ada"),
                                      (msk, "(b) Setelah QA_PIXEL — awan jadi NoData"),
                                      (qa_cloud, "(c) Peta awan QA_PIXEL (merah = dibuang)"))):
        ax = fig.add_subplot(gs[0, j])
        if j == 2:
            ax.imshow(qa_cloud, cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
                      aspect="auto")
            ax.imshow(np.ma.masked_where(~qa_cloud, qa_cloud), cmap="Reds",
                      vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        else:
            ax.imshow(np.ma.masked_invalid(img), cmap=cm, vmin=vmin, vmax=vmax,
                      interpolation="nearest", aspect="auto")
        ax.set_title(judul, fontsize=10.5)
        ax.set_xticks([]); ax.set_yticks([])
        axs_row0.append(ax)

    # colorbar suhu: tanpa ini warna kuning/ungu tidak punya arti kuantitatif
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=axs_row0, orientation="horizontal",
                      fraction=0.046, pad=0.02)
    cb.set_label("Suhu permukaan (°C) — panel (a) mentah dan (b) setelah QA_PIXEL",
                 fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # --- patch tersisa
    hr_files = sorted(glob.glob(os.path.join(PILOT, "hr", "*.npy")))
    print("patch pilot:", len(hr_files))
    # Ambil contoh berlapis menurut fraksi sah, supaya terlihat juga patch yang
    # hanya sedikit di atas ambang 80% (bukan semuanya 100% sah).
    fraksi = []
    rng = np.random.default_rng(7)
    def _mask_path(hr_path):
        # JANGAN pakai str.replace("/hr/"): path Windows memakai backslash.
        d, b = os.path.split(hr_path)
        return os.path.join(os.path.dirname(d), "mask", b)

    for i in rng.choice(len(hr_files), min(600, len(hr_files)), replace=False):
        f = hr_files[i]
        hr0 = np.load(f)
        mk0 = np.load(_mask_path(f)) > 0.5
        fraksi.append((float((np.isfinite(hr0) & mk0).mean()), f))
    fraksi.sort()
    pilih = [fraksi[min(len(fraksi) - 1, int(len(fraksi) * q))][1]
             for q in (0.02, 0.10, 0.25, 0.45, 0.70, 0.95)]
    for k, f in enumerate(pilih):
        hr = np.load(f).astype("float32")
        mk = (np.load(_mask_path(f)) > 0.5) & np.isfinite(hr)
        ax = fig.add_subplot(gs[1 + k // 3, k % 3])
        ax.imshow(np.ma.masked_invalid(hr), cmap=cm, vmin=vmin, vmax=vmax,
                  interpolation="nearest")
        # garis batas piksel tidak sah
        ax.contour(~mk, levels=[0.5], colors="#38bdf8", linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"patch tersisa {k+1}/6 · sah {mk.mean()*100:.1f}%", fontsize=8)

    fig.suptitle("Hasil rebuild pilot dengan QA_PIXEL — 1 scene (LC91230642023136LGN00)",
                 fontsize=12.5, y=0.955)
    fig.text(0.5, 0.012,
             "Patch dipertahankan hanya bila ≥80% pikselnya sah setelah awan, bayangan, "
             "dan cirrus dibuang menurut QA_PIXEL; garis biru = batas piksel tidak sah.",
             ha="center", fontsize=9, color="#334155")
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("tersimpan:", OUT)


if __name__ == "__main__":
    main()