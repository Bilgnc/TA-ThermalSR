"""G7 — Panel Quality Control cloud masking (gambar siap-paper).

Menghasilkan DUA gambar dengan label yang tegas jujur:

1. `qc_cloud_mask_nyata_*.png` — QC pada **scene nyata** dari dataset sekarang.
   Data mentah kita hanya berisi `ST_B10` (tanpa `QA_PIXEL`), sehingga masking
   berjalan di jalur **validitas DN** (fill/NoData). Judul gambar menyatakan itu
   eksplisit supaya tidak ada klaim "cloud-free".

2. `qc_cloud_mask_demo_*.png` — **demonstrasi modul** memakai QA_PIXEL
   SINTETIK (bukan data nyata) untuk memperlihatkan bahwa modul memang bisa
   memisahkan fill / dilated cloud / cirrus / cloud / cloud shadow. Sesuai aturan
   proyek: awan TIDAK ditebak dari ST_B10 — karena itu demonstrasi ini ditandai
   "sintetik" pada judul dan taksonominya.

Usage:
    python backend/scripts/make_qc_figure.py
    python backend/scripts/make_qc_figure.py --mode nyata
    python backend/scripts/make_qc_figure.py --mode demo --tile 512
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import rasterio                                  # noqa: E402
from rasterio.windows import Window              # noqa: E402

from src.data.cloud_masking import (             # noqa: E402
    CloudMaskConfig, apply_mask, build_landsat_c2_valid_mask, decode_qa_pixel,
    masked_statistics, summarize_mask,
)
from src.data.preprocessing import landsat_dn_to_celsius  # noqa: E402

QA_BITS = ("fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow", "snow")
FLAG_COLORS = {
    "valid": "#1b9e77",
    "cloud": "#d95f02",
    "cirrus": "#7570b3",
    "dilated_cloud": "#e7298a",
    "cloud_shadow": "#666666",
    "fill": "#e6e6e6",
    "snow": "#a6cee3",
    "invalid_lain": "#b3b3b3",
}


def pick_window(tile: int, target_invalid: float = 0.30,
                scenes: int = 12, n_frac: int = 6) -> tuple[str, Window, np.ndarray, float]:
    """Cari window yang PALING INFORMATIF, bukan yang paling buruk.

    Mengambil invalid-fraction terdekat dengan `target_invalid` (default 30 %)
    karena panel 100 % tidak-valid tidak memperlihatkan apa pun (kejadian nyata:
    window pertama yang dipilih justru 100 % fill → panel kosong). Bila semua
    window nyaris bersih, dipakai window dengan valid fraction tertinggi.
    """
    best_informative = None
    best_clean = None
    for scene in sorted(glob.glob("dataset/raw/landsat_java/*.tif"))[:scenes]:
        with rasterio.open(scene) as src:
            if src.width < tile or src.height < tile:
                continue
            for i in range(n_frac):
                frac = (i + 1) / (n_frac + 1)
                col = int((src.width - tile) * frac)
                row = int((src.height - tile) * frac)
                win = Window(col, row, tile, tile)
                a = src.read(1, window=win)
                inv = float(((a <= 0) | ~np.isfinite(a)).mean())
                score = -abs(inv - target_invalid)
                if 0.02 <= inv <= 0.85 and (best_informative is None
                                            or score > best_informative[4]):
                    best_informative = (scene, win, a, inv, score)
                if best_clean is None or inv < best_clean[3]:
                    best_clean = (scene, win, a, inv, 0.0)
    chosen = best_informative or best_clean
    if chosen is None:
        raise SystemExit("tidak menemukan window valid di scene mana pun")
    scene, win, a, inv = chosen[:4]
    print(f"[INFO] window terpilih: tidak valid {inv*100:.1f}% "
          f"(target {target_invalid*100:.0f}%)")
    return scene, win, a, inv


def synthetic_qa(shape: tuple[int, int], seed: int = 42) -> np.ndarray:
    """QA_PIXEL sintetik berisi semua flag (untuk DEMO modul, bukan data nyata)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    qa = np.zeros(shape, dtype=np.uint16)

    def blob(cy, cx, r, bit):
        m = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2
        qa[m] |= (1 << bit)
        return m

    blob(h * 0.30, w * 0.35, min(h, w) * 0.16, 3)          # cloud
    blob(h * 0.62, w * 0.60, min(h, w) * 0.11, 3)          # cloud (kedua)
    blob(h * 0.28, w * 0.36, min(h, w) * 0.22, 1)          # dilated cloud
    blob(h * 0.75, w * 0.25, min(h, w) * 0.09, 2)          # cirrus
    blob(h * 0.55, w * 0.85, min(h, w) * 0.08, 4)          # cloud shadow
    qa[: max(1, int(h * 0.06)), :] |= (1 << 0)             # fill (baris atas)
    # sedikit derau "clear" agar terlihat piksel valid
    noise = rng.random(shape) < 0.02
    qa[noise & (qa == 0)] |= (1 << 7)
    return qa


def category_map(valid: np.ndarray, flags: dict) -> np.ndarray:
    """Peta kategori per piksel untuk visualisasi mask."""
    cat = np.full(valid.shape, 6, dtype=np.uint8)          # 6 = tidak valid lain
    cat[valid] = 0                                          # 0 = valid
    for name, code in (("fill", 5), ("cloud", 1), ("cirrus", 2),
                       ("dilated_cloud", 3), ("cloud_shadow", 4)):
        p = flags.get(name)
        if p is not None:
            cat[np.asarray(p["mask"])] = code
    return cat


def render(tag: str, title: str, subtitle: str, temp_before: np.ndarray,
           temp_after: np.ndarray, cat: np.ndarray, summary: dict,
           notes: list[str], outdir: str, dpi: int, vmin, vmax) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    order = ["valid", "cloud", "cirrus", "dilated_cloud", "cloud_shadow",
             "fill", "invalid_lain"]
    cmap = ListedColormap([FLAG_COLORS[k] for k in order])
    norm = BoundaryNorm(np.arange(-0.5, len(order) + 0.5, 1), cmap.N)

    fig = plt.figure(figsize=(15.2, 5.6), dpi=dpi)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.85], wspace=0.18)

    ax0 = fig.add_subplot(gs[0, 0])
    im = ax0.imshow(temp_before, cmap="inferno", vmin=vmin, vmax=vmax)
    ax0.set_title("(a) Suhu sebelum masking", fontsize=9.5, fontweight="bold")
    plt.colorbar(im, ax=ax0, fraction=0.046, label="°C")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(cat, cmap=cmap, norm=norm, interpolation="nearest")
    ax1.set_title("(b) Peta mask per piksel", fontsize=9.5, fontweight="bold")
    handles = [plt.Line2D([], [], marker="s", linestyle="none", markersize=7,
                          markerfacecolor=FLAG_COLORS[k], markeredgecolor="#334155",
                          label=k.replace("_", " ")) for k in order]
    ax1.legend(handles=handles, fontsize=6.8, loc="upper center",
               bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(np.ma.masked_invalid(temp_after), cmap="inferno",
               vmin=vmin, vmax=vmax)
    ax2.set_title("(c) Suhu setelah masking (putih = tidak valid)",
                  fontsize=9.5, fontweight="bold")

    ax3 = fig.add_subplot(gs[0, 3])
    names = [k for k in order if k != "invalid_lain"]
    fracs = []
    for k in names:
        if k == "valid":
            fracs.append(summary["valid_fraction"] * 100)
        else:
            fracs.append(summary["flags"].get(k, {}).get("fraction", 0.0) * 100)
    ax3.barh(names, fracs, color=[FLAG_COLORS[k] for k in names],
             edgecolor="#334155")
    for i, v in enumerate(fracs):
        if v > 0.2:
            ax3.text(v + 0.6, i, f"{v:.2f}%", va="center", fontsize=7.4)
    ax3.set_xlabel("% piksel", fontsize=8)
    ax3.set_title("(d) Komposisi piksel", fontsize=9.5, fontweight="bold")
    ax3.grid(axis="x", alpha=0.25, linestyle=":")
    ax3.tick_params(axis="y", labelsize=8)
    txt = (f"n = {summary['n_pixels']:,} px\n"
           f"valid = {summary['valid_fraction']*100:.2f}%\n"
           f"cloud+cirrus+shadow =\n   {summary['cloud_related_fraction']*100:.2f}%")
    ax3.text(0.98, 0.04, txt, transform=ax3.transAxes, ha="right", va="bottom",
             fontsize=7.4, bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc",
                                     ec="#94a3b8"))

    for ax in (ax0, ax1, ax2):
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.925, subtitle, ha="center", fontsize=8.8, color="#334155")
    if notes:
        fig.text(0.5, 0.015, " · ".join(notes), ha="center", fontsize=7.6,
                 color="#b45309")
    fig.tight_layout(rect=(0, 0.05, 1, 0.90))

    png = os.path.join(outdir, f"qc_cloud_mask_{tag}_{datetime.now():%Y%m%d_%H%M}.png")
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["nyata", "demo", "both"])
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    trace = {"generated_at": datetime.now().isoformat(timespec="seconds"),
             "figures": {}}

    scene, win, dn, inv = pick_window(args.tile)
    print(f"Scene: {os.path.basename(scene)} · window ({int(win.col_off)},"
          f"{int(win.row_off)}) {args.tile}×{args.tile} · tidak valid {inv*100:.1f}%")

    # ---------------- (1) NYATA: jalur validitas DN ----------------
    if args.mode in ("nyata", "both"):
        temp_c = landsat_dn_to_celsius(dn)
        valid, info = build_landsat_c2_valid_mask(st_b10=dn,
                                                  config=CloudMaskConfig())
        summary = summarize_mask(valid, info["flags"])
        temp_after = apply_mask(temp_c, valid, fill_value=np.nan)
        stats = masked_statistics(temp_c, valid)
        vmin, vmax = (float(stats["min"]), float(stats["max"])) \
            if stats["n"] else (0.0, 50.0)
        png = render(
            "nyata", "Quality control cloud masking pada scene nyata (validitas DN)",
            f"{os.path.basename(scene)} · window ({int(win.col_off)},{int(win.row_off)}) "
            f"{args.tile}×{args.tile} px · QA_PIXEL TIDAK tersedia pada dataset ini sehingga "
            "hanya fill/NoData yang dapat dimask",
            temp_c, temp_after, category_map(valid, info["flags"]), summary,
            info["notes"], args.outdir, args.dpi, vmin, vmax)
        print(f"[1] {png}")
        trace["figures"]["nyata"] = {
            "file": png, "scene": os.path.basename(scene),
            "window": [int(win.col_off), int(win.row_off), args.tile],
            "qa_available": bool(info["qa_available"]), "source": info["source"],
            "summary": {"n_pixels": summary["n_pixels"],
                        "valid_fraction": summary["valid_fraction"],
                        "flags": {k: v["count"] for k, v in summary["flags"].items()}},
            "notes": info["notes"],
        }

    # ---------------- (2) DEMO: QA_PIXEL sintetik ----------------
    if args.mode in ("demo", "both"):
        qa = synthetic_qa(dn.shape)
        temp_c = landsat_dn_to_celsius(dn)
        valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=dn,
                                                  config=CloudMaskConfig())
        summary = summarize_mask(valid, info["flags"])
        temp_after = apply_mask(temp_c, valid, fill_value=np.nan)
        stats = masked_statistics(temp_c, valid)
        vmin, vmax = (float(stats["min"]), float(stats["max"])) \
            if stats["n"] else (0.0, 50.0)
        png = render(
            "demo", "DEMONSTRASI modul cloud masking — QA_PIXEL SINTETIK (bukan data nyata)",
            f"Modul mampu memisahkan fill / dilated cloud / cirrus / cloud / cloud shadow "
            f"memakai QA_PIXEL (bitmask {info['config']['qa_bitmask']}); awan TIDAK ditebak dari ST_B10",
            temp_c, temp_after, category_map(valid, info["flags"]), summary, [],
            args.outdir, args.dpi, vmin, vmax)
        print(f"[2] {png}")
        trace["figures"]["demo"] = {
            "file": png, "qa_available": bool(info["qa_available"]),
            "source": info["source"], "label": "QA_PIXEL SINTETIK (demonstrasi modul)",
            "summary": {"n_pixels": summary["n_pixels"],
                        "valid_fraction": summary["valid_fraction"],
                        "flags": {k: v["count"] for k, v in summary["flags"].items()}},
        }

    jp = os.path.join(args.outdir,
                      f"qc_cloud_mask_{datetime.now():%Y%m%d_%H%M}.json")
    trace["source_scene"] = os.path.basename(scene)
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)
    print(f"Jejak   : {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())