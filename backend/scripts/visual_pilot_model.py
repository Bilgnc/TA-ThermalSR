"""Perbandingan visual + metrik: model lama (DN) diterapkan pada patch ber-QA.

Keluaran:
  results/figures/pilot_qa_model_vs_bicubic.png
  stdout: tabel PSNR/SSIM per kelompok fraksi sah
"""
import os
import sys
import glob

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from src.evaluation.evaluator import calculate_metrics
from src.models.residual_thermal_sr import ResidualThermalSR

PILOT = "dataset/processed/pilot_qa/train"
CKPT = "outputs/checkpoints_bicubic/best_model.pth"
OUT = "results/figures/pilot_qa_model_vs_bicubic.png"
TN, TX = -10.0, 100.0


def muat(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    cfg = (ck.get("config") or {}).get("model", {}) or {}
    m = ResidualThermalSR(in_channels=int(sd["head.weight"].shape[1]),
                          num_blocks=int(cfg.get("num_residual_blocks", 8)),
                          features=int(cfg.get("channels", 64)),
                          upscale_factor=int(cfg.get("upscale_factor", 4)))
    m.load_state_dict(sd)
    return m.to(device).eval(), ck.get("epoch")


def mask_path(hr):
    d, b = os.path.split(hr)
    return os.path.join(os.path.dirname(d), "mask", b)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, epoch = muat(CKPT, device)
    print(f"ckpt epoch {epoch} | device {device}")

    files = sorted(glob.glob(os.path.join(PILOT, "hr", "*.npy")))
    rng = np.random.default_rng(3)
    sample = [files[i] for i in rng.choice(len(files), min(400, len(files)), replace=False)]

    bins = {"80–90%": [], "90–99%": [], "99–100%": []}
    contoh = {}
    for f in sample:
        hr = np.load(f).astype("float32")
        lr = np.load(os.path.join(os.path.dirname(os.path.dirname(f)), "lr",
                                  os.path.basename(f))).astype("float32")
        mk = (np.load(mask_path(f)) > 0.5) & np.isfinite(hr)
        if np.isfinite(lr).mean() < 0.80:
            continue
        frak = float(mk.mean())
        if frak < 0.80:
            continue

        x = torch.from_numpy((lr - TN) / (TX - TN)).float()[None, None].to(device)
        with torch.no_grad():
            y = model(x).cpu()[0, 0].numpy()
        bic = F.interpolate(torch.from_numpy((lr - TN) / (TX - TN))[None, None].float(),
                            scale_factor=4, mode="bicubic",
                            align_corners=False)[0, 0].numpy()
        tgt = (hr - TN) / (TX - TN)

        mb = calculate_metrics(bic, tgt, data_range=1.0, valid_mask=mk)
        mm = calculate_metrics(y, tgt, data_range=1.0, valid_mask=mk)

        kunci = "80–90%" if frak < 0.90 else ("90–99%" if frak < 0.99 else "99–100%")
        bins[kunci].append((mb["PSNR"], mm["PSNR"], mb["SSIM"], mm["SSIM"],
                            mb["MAE"], mm["MAE"]))
        if kunci not in contoh or frak < contoh[kunci][0]:
            contoh[kunci] = (frak, hr, bic, y, mk)

    print("\nkelompok      n   bicubic   model    gain   SSIM_b  SSIM_m")
    for k, v in bins.items():
        if not v:
            continue
        a = np.array(v)
        print(f"{k:10} {len(v):4d}  {a[:,0].mean():7.2f} {a[:,1].mean():7.2f} "
              f"{a[:,1].mean()-a[:,0].mean():+6.2f}   {a[:,2].mean():.4f}  {a[:,3].mean():.4f}")

    fig, axes = plt.subplots(3, 3, figsize=(10.5, 11), facecolor="white")
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#d1d5db")
    for i, k in enumerate(("80–90%", "90–99%", "99–100%")):
        if k not in contoh:
            continue
        frak, hr, bic, y, mk = contoh[k]
        vmin, vmax = np.nanpercentile(hr, [2, 98])
        for j, (img, judul) in enumerate((
                (hr, f"HR asli (target) — sah {frak*100:.1f}%"),
                (bic * (TX - TN) + TN, "Bicubic"),
                (y * (TX - TN) + TN, "Model (epoch 21)"))):
            ax = axes[i, j]
            ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=vmin, vmax=vmax,
                      interpolation="nearest")
            ax.contour(~mk, levels=[0.5], colors="#38bdf8", linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(judul, fontsize=8.5)
        axes[i, 0].set_ylabel(f"sah {frak*100:.1f}%", fontsize=8.5)
    fig.suptitle("Model lama pada patch ber-QA_PIXEL — apakah tetap baik di tepi awan?",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT, dpi=150)
    print("\ntersimpan:", OUT)


if __name__ == "__main__":
    main()