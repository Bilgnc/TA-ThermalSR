"""Gambar 4.4 versi dua panel: Jawa barat & timur ditumpuk vertikal.

Peta mosaik berasio 3,2:1; pada lebar cetak 15,5 cm tingginya hanya ~5 cm
sehingga judul, label koordinat, dan colorbar menjadi mikroskopis. Dengan
memecah peta menjadi dua panel (sedikit tumpang tindih di tengah), tinggi
efektif berlipat dua dan seluruh anotasi terbaca.

Masukan : results/full_java/peta_java_sr_v11.tif (suhu °C, EPSG:4326)
Keluaran: results/full_java/peta_java_sr_v11_panels.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import rasterio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TIF = os.path.join(ROOT, "results", "full_java", "peta_java_sr_v11.tif")
OUT = os.path.join(ROOT, "results", "full_java", "peta_java_sr_v11_panels.png")

VMIN, VMAX = 8.0, 48.0


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    with rasterio.open(TIF) as ds:
        a = ds.read(1).astype("float32")
        tr = ds.transform
        nod = ds.nodata
    if nod is not None:
        a[a == nod] = np.nan
    h, w = a.shape
    print(f"raster {w}x{h}")

    lon0, lat0 = tr.c, tr.f
    lon1, lat1 = tr.c + w * tr.a, tr.f + h * tr.e
    print(f"extent {lon0:.3f}..{lon1:.3f} E, {lat1:.3f}..{lat0:.3f} S")

    # dua jendela dengan tumpang tindih 8% supaya tidak ada wilayah terpotong
    jendela = [("(a) Jawa bagian barat", 0.00, 0.56),
               ("(b) Jawa bagian timur", 0.44, 1.00)]

    fig, axes = plt.subplots(2, 1, figsize=(16.5, 11.6), dpi=200,
                             gridspec_kw={"hspace": 0.16})
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#bfdbfe")

    for ax, (judul, f0, f1) in zip(axes, jendela):
        x0, x1 = int(w * f0), int(w * f1)
        sub = a[:, x0:x1]
        ext = (lon0 + x0 * tr.a, lon0 + x1 * tr.a, lat0, lat1)
        im = ax.imshow(sub, cmap=cmap, norm=Normalize(VMIN, VMAX),
                       extent=ext, interpolation="nearest", aspect="auto")
        ax.set_title(judul, fontsize=14, loc="left", fontweight="bold")
        ax.set_xlabel("Bujur Timur (°BT)", fontsize=12)
        ax.set_ylabel("Lintang Selatan (°LS)", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.grid(color="white", alpha=0.18, linewidth=0.6, linestyle=":")
        # garis pemisah jendela, supaya pembaca tahu panel bertumpang tindih
        for xg in (ext[0], ext[1]):
            ax.axvline(xg, color="white", linewidth=0.8, alpha=0.35)

    fig.suptitle("Peta Suhu Permukaan Termal — Pulau Jawa (ResidualThermalSR 4×)",
                 fontsize=16, fontweight="bold", y=0.975)
    fig.text(0.5, 0.945,
             "Komposit 20 scene Landsat 9 ST_B10 · gap/outlier (<6 °C atau >65 °C) "
             "diinterpolasi nearest-valid · dua panel bertumpang tindih 12% di tengah",
             ha="center", fontsize=10.5, color="#334155")

    cax = fig.add_axes([0.20, 0.045, 0.60, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Suhu permukaan (°C)", fontsize=12)
    cb.ax.tick_params(labelsize=11)

    fig.tight_layout(rect=(0, 0.075, 1, 0.935))
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("tersimpan:", OUT, os.path.getsize(OUT), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())