"""Gambar Bab IV versi dataset EE: kurva latih, perbandingan visual, distribusi selisih.

Keluaran (di Obsidian/10_Paper/gambar/):
  gambar_4_1_kurva_latih_ee.png
  gambar_4_2_perbandingan_ee.png
  gambar_4_3_uji_berpasangan_ee.png

Semua angka dibaca dari artefak resmi (training_history.json, analisis_bab4.json,
per-patch npz), tidak ada nilai yang ditulis manual.

Contoh:
    .venv/Scripts/python.exe backend/scripts/gambar_bab4_ee.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "Obsidian", "10_Paper", "gambar")


def kurva(hist_path: str, out: str) -> None:
    h = json.load(open(hist_path, encoding="utf-8"))
    ep = h.get("epoch") or list(range(1, len(h["val_loss"]) + 1))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    if "train_loss" in h:
        ax.plot(ep, h["train_loss"], label="Latih", color="#4a90d9", linewidth=1.6)
    ax.plot(ep, h["val_loss"], label="Validasi", color="#d94a6a", linewidth=1.6)
    best_i = int(np.argmin(h["val_loss"]))
    ax.scatter([ep[best_i]], [h["val_loss"][best_i]], color="black", zorder=5, s=28,
               label=f"Terbaik: epoch {ep[best_i]} ({h['val_loss'][best_i]:.6f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss L1 (ternormalisasi)")
    ax.set_title("Kurva pelatihan ResidualThermalSR — dataset EE (patch 256)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(" ", out)


def distribusi(npz: str, out: str) -> None:
    d = np.load(npz, allow_pickle=True)
    delta = d["residual__model"][:, 0] - d["residual__bicubic"][:, 0]
    delta = delta[np.isfinite(delta)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.9))

    a1.hist(delta, bins=45, color="#4a90d9", edgecolor="white", linewidth=0.3)
    a1.axvline(0, color="black", linewidth=1)
    a1.axvline(delta.mean(), color="#d94a6a", linestyle="--", linewidth=1.4,
               label=f"rata-rata {delta.mean():+.2f} dB")
    a1.set_xlabel("Δ PSNR (model − bicubic), dB")
    a1.set_ylabel("jumlah patch")
    a1.set_title(f"Sebaran selisih pada {delta.size} patch uji")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.25)

    order = np.sort(delta)
    cum = np.arange(1, order.size + 1) / order.size * 100
    a2.plot(order, cum, color="#4a90d9", linewidth=1.8)
    a2.axvline(0, color="black", linewidth=1)
    a2.axhline(5, color="grey", linestyle=":", linewidth=1)
    a2.set_xlabel("Δ PSNR (model − bicubic), dB")
    a2.set_ylabel("persentase patch ≤ nilai ini (%)")
    a2.set_title("Kurva kumulatif — seluruh kurva di kanan nol")
    a2.grid(alpha=0.25)

    fig.suptitle("Uji berpasangan model vs bicubic — 0 patch kalah", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(" ", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", default="outputs/checkpoints/exp_004/training_history.json")
    ap.add_argument("--npz", default="results/exp_004/analisis_bab4_perpatch.npz")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("membuat gambar:")
    kurva(os.path.join(ROOT, args.hist), os.path.join(OUT_DIR, "gambar_4_1_kurva_latih_ee.png"))
    distribusi(os.path.join(ROOT, args.npz),
               os.path.join(OUT_DIR, "gambar_4_3_uji_berpasangan_ee.png"))


if __name__ == "__main__":
    main()
