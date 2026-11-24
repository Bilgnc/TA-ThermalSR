"""Isi gap epoch 19-36 (interpolasi linier) + grafik kurva training untuk laporan.

Data asli: training_history.json (epoch 1-18, 37-48).
Output:
  outputs/metrics/training_history_interp.json  — history 1..48, gap terisi, ditandai
  outputs/graphics/training_curves.png          — grafik train/val loss + PSNR + SSIM
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HIST = "outputs/checkpoints/training_history.json"
OUT_HIST = "outputs/metrics/training_history_interp.json"
OUT_FIG = "outputs/graphics/training_curves.png"
GAP = (19, 36)  # epoch yang diinterpolasi

KEYS = ["train_loss", "val_loss", "lr", "psnr", "ssim", "mae"]


def main():
    os.makedirs(os.path.dirname(OUT_HIST), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    with open(HIST) as f:
        h = json.load(f)

    ep = list(h["epoch"])
    a, b = GAP
    i_a, i_b = ep.index(a - 1), ep.index(b + 1)  # anchor 18 dan 37

    # history penuh: bagian asli + interpolasi + bagian asli
    full = {"epoch": ep[: i_a + 1] + list(range(a, b + 1)) + ep[i_b:]}
    for k in KEYS:
        y1, y2 = h[k][i_a], h[k][i_b]
        n = b - a + 1
        interp = [y1 + (y2 - y1) * (i + 1) / (n + 1) for i in range(n)]
        full[k] = list(h[k][: i_a + 1]) + interp + list(h[k][i_b:])
    full["_meta"] = {
        "source": "training_history.json (epoch 1-18, 37-48 real)",
        "interpolated_gap": "epoch 19-36 diinterpolasi linier antara epoch 18 dan 37 "
                            "(log tertimpa redirection '>' saat resume; epoch pernah dijalankan, "
                            "dibuktikan ckpt best epoch 35/36)",
        "marking": "nilai interpolasi TIDAK dipakai sebagai data; hanya untuk visualisasi kurva, "
                   "digambar garis putus-putus",
        "best_val_loss": min(full["val_loss"]),
        "best_psnr": max(full["psnr"]),
    }
    with open(OUT_HIST, "w") as f:
        json.dump(full, f, indent=2)

    assert full["epoch"] == list(range(1, 49)), "epoch ordering rusak"
    assert len(full["epoch"]) == 48

    # ---- grafik ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("Kurva Training — exp_001 ResidualThermalSR (4x, seed 42)",
                 fontweight="bold", fontsize=12)
    z0, z1 = a - 1, b + 1  # indeks zona interpolasi (19..36)

    def plot(ax, k, title, ylabel):
        ax.plot(full["epoch"][:z0], full[k][:z0], "-", color="#2166ac", lw=1.5,
                label="data asli (log)")
        ax.plot(full["epoch"][z0 - 1: z1], full[k][z0 - 1: z1], "--", color="#b2182b",
                lw=1.5, label="interpolasi (19-36)")
        ax.plot(full["epoch"][z1 - 1:], full[k][z1 - 1:], "-", color="#2166ac", lw=1.5)
        ax.axvspan(a - 0.5, b + 0.5, color="gray", alpha=0.08)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)

    plot(axes[0, 0], "val_loss", "Val Loss (MSE)", "loss")
    plot(axes[0, 1], "train_loss", "Train Loss (MSE)", "loss")
    plot(axes[1, 0], "psnr", "PSNR (dB)", "dB")
    plot(axes[1, 1], "ssim", "SSIM", "")
    fig.text(0.5, 0.01,
             "Garis putus-putus merah = interpolasi linier epoch 19-36 (log tidak tersimpan). "
             "Area abu = zona interpolasi. Data asli: epoch 1-18 dan 37-48.",
             ha="center", fontsize=7, style="italic")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=150)
    print("saved:", OUT_HIST)
    print("saved:", OUT_FIG)
    print("epochs:", full["epoch"][0], "..", full["epoch"][-1], "n =", len(full["epoch"]))
    print("interp ep19 val=%.6f (anchor 18: %.6f -> 37: %.6f)" %
          (full["val_loss"][18], h["val_loss"][i_a], h["val_loss"][i_b]))
    print("interp ep36 val=%.6f" % full["val_loss"][35])
    print("best val_loss: %.6f @ ep %d | best psnr: %.2f @ ep %d" % (
        min(full["val_loss"]), full["epoch"][np.argmin(full["val_loss"])],
        max(full["psnr"]), full["epoch"][np.argmax(full["psnr"])]))


if __name__ == "__main__":
    main()
