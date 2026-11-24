"""Kurva pelatihan (Gambar 4.1) dari training_history.json checkpoint resmi.

Keluaran: results/figures/kurva_latih_bicubic.png
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HIST = ("outputs/checkpoints_qa/training_history.json"
        if os.path.exists("outputs/checkpoints_qa/training_history.json")
        else "outputs/checkpoints_bicubic/training_history.json")
OUT = ("results/figures/kurva_latih_qa.png"
       if os.path.exists("outputs/checkpoints_qa/training_history.json")
       else "results/figures/kurva_latih_bicubic.png")


def main():
    h = json.load(open(HIST))
    ep = np.arange(1, len(h["val_loss"]) + 1)
    tr = np.asarray(h["train_loss"], dtype=float)
    va = np.asarray(h["val_loss"], dtype=float)
    lr = np.asarray(h["lr"], dtype=float)
    best = int(np.argmin(va))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 7.2), dpi=190,
                                 gridspec_kw={"height_ratios": [2, 1]}, sharex=True)

    a1.plot(ep, tr, "-o", ms=3, lw=1.6, color="#0ea5e9", label="loss latih")
    a1.plot(ep, va, "-o", ms=3, lw=1.6, color="#f97316", label="loss validasi")
    a1.scatter([best + 1], [va[best]], s=90, facecolor="none", edgecolor="#111827",
               linewidth=1.4, zorder=5)
    a1.annotate(f"terbaik: epoch {best+1}\nval_loss " + f"{va[best]:.6f}".replace(".", ","),
                (best + 1, va[best]), textcoords="offset points", xytext=(12, 14),
                fontsize=8.5, color="#111827")
    a1.set_ylabel("loss komposit bermask", fontsize=9)
    _tag = "QA_PIXEL (DEC-016)" if "checkpoints_qa" in HIST else "bicubic (protokol lama)"
    a1.set_title(f"Kurva pelatihan ResidualThermalSR — dataset {_tag}", fontsize=11)
    a1.legend(fontsize=8.5, frameon=False)
    a1.grid(alpha=0.25)

    a2.plot(ep, lr, "-s", ms=3, lw=1.5, color="#475569")
    a2.set_ylabel("learning rate", fontsize=9)
    a2.set_xlabel("epoch", fontsize=9)
    a2.set_yscale("log")
    a2.grid(alpha=0.25)

    fig.text(0.5, 0.012,
             "Penurunan learning rate dilakukan otomatis oleh ReduceLROnPlateau "
             "(faktor 0,5; patience 5).",
             ha="center", fontsize=8, color="#334155")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, dpi=190)
    print("tersimpan:", OUT, "| epoch:", len(ep), "| terbaik:", best + 1)


if __name__ == "__main__":
    main()