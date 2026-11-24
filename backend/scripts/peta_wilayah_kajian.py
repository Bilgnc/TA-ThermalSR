"""Gambar 1.1 — peta wilayah kajian + sebaran 20 scene Landsat 9.

Latar: citra optik (Esri World Imagery) yang sudah diunduh.
Kotak: bounding box setiap scene ST_B10 yang benar-benar dipakai.
Keluaran: results/figures/peta_wilayah_kajian.png
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import rasterio

BASEMAP = "results/figures/foto_jawa_optik_polos.png"
SCENES = sorted(glob.glob("dataset/raw/landsat_java/*_ST_B10.tif"))
OUT = "results/figures/peta_wilayah_kajian.png"

# batas gambar latar (sesuai unduhan Esri: 105.0,-9.0,114.9,-5.5)
W, E, S, N = 105.0, 114.9, -9.0, -5.5


def main():
    img = plt.imread(BASEMAP)
    fig, ax = plt.subplots(figsize=(12, 7.6), dpi=190)
    ax.imshow(img, extent=(W, E, S, N), aspect="auto")

    n = 0
    for f in SCENES:
        with rasterio.open(f) as ds:
            b = ds.bounds
            l, r = max(b.left, W), min(b.right, E)
            bo, t = max(b.bottom, S), min(b.top, N)
            if r <= l or t <= bo:
                continue
        ax.add_patch(Rectangle((l, bo), r - l, t - bo, fill=False,
                               edgecolor="#f59e0b", linewidth=2.0, alpha=0.95))
        ax.text(l + 0.05, t - 0.12, f.split("_")[-2][-4:], fontsize=6.5,
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.15", fc="#f59e0b", ec="none", alpha=0.85))
        n += 1

    ax.set_xlim(W, E)
    ax.set_ylim(S, N)
    ax.set_xlabel("Bujur (°BT)", fontsize=9)
    ax.set_ylabel("Lintang (°LS)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(f"Wilayah kajian Pulau Jawa dan sebaran {n} scene Landsat 9 ST_B10",
                 fontsize=12, pad=10)
    ax.grid(color="white", linewidth=0.4, alpha=0.35)
    fig.text(0.5, 0.015,
             "Kotak oranye = cakupan tiap scene yang dipakai (label = tahun). "
             "Latar citra optik: Esri World Imagery.",
             ha="center", fontsize=8, color="#334155")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, dpi=190)
    print("tersimpan:", OUT, "| scene:", n)


if __name__ == "__main__":
    main()