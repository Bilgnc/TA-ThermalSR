"""Gambar perbandingan arsitektur pada dataset EE (patch 256, split uji).

Membaca hasil `evaluate_ee_patches.py` per arsitektur:
  results/exp_002/eval_test.json                 (ResidualThermalSR, model utama)
  results/exp_002/eval_cmp_espcn.json            (ESPCN)
  results/exp_002/eval_cmp_vdsr.json             (VDSR)
  results/exp_002/eval_cmp_edsr.json             (EDSR)

Panel kiri: PSNR model vs baseline bicubic per arsitektur.
Panel kanan: ΔPSNR terhadap bicubic + jumlah parameter (label).

Contoh:
    .venv/Scripts/python.exe backend/scripts/make_arch_figure.py
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT = [
    ("ResidualThermalSR (utama)", "results/exp_004/eval_test.json", "#d94a6a"),
    ("ESPCN", "results/exp_004/eval_cmp_espcn.json", "#4a90d9"),
    ("VDSR", "results/exp_004/eval_cmp_vdsr.json", "#8f6cd9"),
    ("EDSR", "results/exp_004/eval_cmp_edsr.json", "#3fa88b"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/perbandingan_arsitektur_ee.png")
    args = ap.parse_args()

    rows = []
    for label, path, color in DEFAULT:
        if not os.path.exists(path):
            print(f"  [lewat] {path} belum ada")
            continue
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        rows.append({
            "label": label, "color": color,
            "psnr": d["model"]["psnr_stats"]["mean"],
            "ssim": d["model"]["ssim_stats"]["mean"],
            "mae": d["model"]["mae_stats"]["mean"],
            "bicubic": d["bicubic"]["psnr_stats"]["mean"],
            "params": d["_meta"].get("params"),
            "epoch": d["_meta"].get("ckpt_epoch"),
            "n": d["_meta"]["n_patches"],
        })
    if not rows:
        raise SystemExit("Tidak ada JSON evaluasi yang bisa digambar.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(rows))
    w = 0.38
    base = rows[0]["bicubic"]

    ax1.bar(x - w / 2, [r["bicubic"] for r in rows], width=w, color="#9aa5b1",
            label="Bicubic (baseline)")
    ax1.bar(x + w / 2, [r["psnr"] for r in rows], width=w,
            color=[r["color"] for r in rows], label="Model")
    for i, r in enumerate(rows):
        ax1.text(i - w / 2, r["bicubic"] + 0.06, f"{r['bicubic']:.2f}", ha="center", fontsize=7.5)
        ax1.text(i + w / 2, r["psnr"] + 0.06, f"{r['psnr']:.2f}", ha="center", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["label"].replace(" (utama)", "") for r in rows], fontsize=8.5)
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_title("PSNR model vs baseline bicubic (patch 256, uji Jawa Timur)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8, loc="upper right", framealpha=0.95)

    deltas = [r["psnr"] - base for r in rows]
    bars = ax2.bar(x, deltas, color=[r["color"] for r in rows], width=0.6,
                   edgecolor="white", linewidth=0.6)
    for b, r, v in zip(bars, rows, deltas):
        p = f"\n{r['params']:,} param" if r["params"] else ""
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:+.2f}{p}",
                 ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"].replace(" (utama)", "") for r in rows], fontsize=8.5)
    ax2.set_ylabel("Δ PSNR terhadap bicubic (dB)")
    ax2.set_title("Keunggulan tiap arsitektur terhadap bicubic")
    ax2.axhline(0, color="black", linewidth=1)
    _lo = min(0.0, min(deltas) * 1.5)
    _hi = max(0.0, max(deltas) * 1.35)
    ax2.set_ylim(_lo, _hi)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Perbandingan arsitektur — dataset EE, {rows[0]['n']} patch uji, "
                 f"normalisasi & mask sama", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"Gambar: {args.out}")
    for r in rows:
        print(f"  {r['label']:26s} PSNR {r['psnr']:7.3f} | Δ {r['psnr']-base:+.3f} | "
              f"SSIM {r['ssim']:.4f} | MAE {r['mae']:.6f} | param {r['params']}")


if __name__ == "__main__":
    main()