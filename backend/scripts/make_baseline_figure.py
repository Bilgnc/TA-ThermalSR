"""Gambar perbandingan baseline (nearest / bilinear / bicubic) vs model SR.

Membaca JSON hasil `evaluate_ee_patches.py` lalu menggambar:
  (kiri)  PSNR tiap metode untuk tiap eksperimen,
  (kanan) selisih PSNR model terhadap tiap baseline.

Contoh:
    .venv/Scripth/python.exe backend/scripts/make_baseline_figure.py
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ["nearest", "bilinear", "bicubic", "model"]
LABEL = {"nearest": "Nearest", "bilinear": "Bilinear", "bicubic": "Bicubic", "model": "Model SR"}
COLOR = {"nearest": "#9aa5b1", "bilinear": "#6c8ebf", "bicubic": "#4a90d9", "model": "#d94a6a"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", nargs="+", default=["002", "003"])
    ap.add_argument("--out", default="results/perbandingan_baseline_ee.png")
    args = ap.parse_args()

    data = {}
    for e in args.exp:
        p = f"results/exp_{e}/eval_test.json"
        with open(p, encoding="utf-8") as fh:
            data[e] = json.load(fh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(METHODS))
    n_exp = len(data)
    w = 0.8 / n_exp

    for i, (e, d) in enumerate(data.items()):
        vals = [d[m]["psnr_stats"]["mean"] for m in METHODS]
        offs = x - 0.4 + w * (i + 0.5)
        bars = ax1.bar(offs, vals, width=w * 0.92, label=f"exp_{e}",
                       color=[COLOR[m] for m in METHODS], alpha=0.95 if i == 0 else 0.55,
                       edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}",
                     ha="center", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([LABEL[m] for m in METHODS])
    ax1.set_ylabel("PSNR (dB), rata-rata patch uji")
    ax1.set_title("PSNR per metode interpolasi dan model")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # panel kanan: selisih model terhadap tiap baseline
    for i, (e, d) in enumerate(data.items()):
        deltas = [d["model"]["psnr_stats"]["mean"] - d[m]["psnr_stats"]["mean"] for m in METHODS[:3]]
        offs = np.arange(3) - 0.4 + w * (i + 0.5)
        bars = ax2.bar(offs, deltas, width=w * 0.92, color="#d94a6a",
                       alpha=0.95 if i == 0 else 0.55, edgecolor="white", linewidth=0.6,
                       label=f"exp_{e}")
        for b, v in zip(bars, deltas):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:+.2f}",
                     ha="center", fontsize=7.5)

    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels([f"vs {LABEL[m]}" for m in METHODS[:3]])
    ax2.set_ylabel("Δ PSNR model − baseline (dB)")
    ax2.set_title("Keunggulan model terhadap tiap baseline")
    ax2.axhline(0, color="black", linewidth=1)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    n_p = ", ".join(f"exp_{e}={d['_meta']['n_patches']} patch" for e, d in data.items())
    fig.suptitle(f"Dataset EE (dari pembimbing) — split uji Jawa Timur · {n_p}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"Gambar: {args.out}")
    for e, d in data.items():
        for m in METHODS:
            print(f"  exp_{e} {m:9s} {d[m]['psnr_stats']['mean']:.3f} dB  "
                  f"SSIM {d[m]['ssim_stats']['mean']:.4f}")


if __name__ == "__main__":
    main()