"""Gambar 1.1 — wilayah kajian + garis waktu 20 akuisisi Landsat 9.

Semua scene dipotong pada AOI yang sama (105–115 BT, 9–5,4 LS), sehingga peta
footprint per scene akan bertumpuk. Karena itu gambar disusun dua panel:
(a) AOI pada citra optik, (b) garis waktu tanggal akuisisi + tutupan awan.
"""
import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASEMAP = "results/figures/foto_jawa_optik_polos.png"
SCENES = "dataset/metadata/selected_scenes.json"
OUT = "results/figures/peta_wilayah_kajian.png"
W, E, S, N = 105.0, 114.9, -9.0, -5.5


def main():
    scenes = json.load(open(SCENES))
    if isinstance(scenes, dict):
        scenes = scenes.get("scenes", [])
    print("scene:", len(scenes))

    fig = plt.figure(figsize=(12.4, 8.4), dpi=190)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1], hspace=0.32)

    ax = fig.add_subplot(gs[0])
    ax.imshow(plt.imread(BASEMAP), extent=(W, E, S, N), aspect="auto")
    ax.add_patch(Rectangle((105.0, -9.0), 10.0, 3.6, fill=False,
                           edgecolor="#f59e0b", linewidth=2.2, linestyle="--"))
    ax.text(110.0, -8.75, "AOI kajian: 105–115° BT, 9–5,4° LS",
            fontsize=9, ha="center", color="#111827",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f59e0b", ec="none", alpha=0.9))
    ax.set_xlim(W, E)
    ax.set_ylim(S, N)
    ax.set_xlabel("Bujur (°BT)", fontsize=9.5)
    ax.grid(alpha=0.2, linestyle=":")
    ax.set_ylabel("Lintang (°LS)", fontsize=9.5)
    ax.tick_params(labelsize=9)
    ax.set_title("(a) Wilayah kajian — Pulau Jawa dan AOI pemotongan scene",
                 fontsize=10.5, loc="left")

    ax2 = fig.add_subplot(gs[1])
    for s in sorted(scenes, key=lambda x: x.get("date", "")):
        d = date.fromisoformat(s["date"])
        cc = s.get("cloud", 0) or 0   # kunci di selected_scenes.json = "cloud"
        warna = "#0ea5e9" if d.year == 2023 else "#f97316"
        ax2.scatter(d, cc, s=28 + cc * 8, color=warna, alpha=0.85,
                    edgecolor="white", linewidth=0.6, zorder=3)
        # Label per titik dihapus: 20 ID bertumpuk dan tidak terbaca.
    ax2.axhline(10, color="#94a3b8", linewidth=0.8, linestyle=":")
    ax2.text(0.015, 0.92, "12 scene latih (2023) — 11 menghasilkan patch", transform=ax2.transAxes,
             fontsize=8, color="#0ea5e9", fontweight="bold")
    ax2.text(0.015, 0.82, "8 scene validasi (2024)", transform=ax2.transAxes,
             fontsize=8, color="#f97316", fontweight="bold")
    ax2.set_ylabel("Tutupan awan metadata (%)", fontsize=8.5)
    ax2.set_xlabel("Tanggal akuisisi", fontsize=8.5)
    ax2.tick_params(labelsize=9)
    ax2.grid(alpha=0.25, axis="both")
    ax2.set_title("(b) 20 akuisisi — biru = latih 2023 (11 berpatch), oranye = validasi 2024; "
                  "ukuran titik = tutupan awan", fontsize=10.5, loc="left")
    fig.autofmt_xdate(rotation=35)

    # Tanpa suptitle: caption "Gambar 1.1 ..." sudah ada di dokumen, agar tidak dobel.
    fig.text(0.5, 0.012, "Semua scene dipotong pada AOI yang sama, sehingga cakupan "
                         "spasialnya identik; yang berbeda adalah tanggal akuisisi.",
             ha="center", fontsize=8, color="#334155")
    fig.savefig(OUT, dpi=190, bbox_inches="tight")
    print("tersimpan:", OUT)


if __name__ == "__main__":
    main()