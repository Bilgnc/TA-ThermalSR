"""Buat gambar contoh hasil SR untuk exp_002 (atau exp_003) — PNG siap tempel.

Memilih tiga patch dari split uji: gain terbesar, gain di median, dan gain terkecil
(termasuk bila ada patch yang kalah dari bicubic), lalu menggambar 4 panel:
input LR (diperbesar), baseline bicubic, hasil SR model, dan |SR − HR|.

Contoh:
    .venv/Scripts/python.exe backend/scripts/make_sample_figure.py \
        --config configs/exp_002.yaml --split test \
        --out results/exp_002/contoh_hasil_exp_002.png
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset  # noqa: E402
from src.evaluation.evaluator import calculate_metrics  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/exp_002.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--per-patch", default=None, help="npz hasil per_patch_metrics.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cmap", default="inferno")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    exp_id = cfg["experiment"]["id"]
    res_dir = Path(cfg.get("evaluation", {}).get("results_dir", f"results/{exp_id}"))
    ckpt = args.ckpt or os.path.join(cfg["training"]["checkpoint_dir"], "best_model.pth")
    npz = args.per_patch or str(res_dir / f"per_patch_{args.split}.npz")
    out = args.out or str(res_dir / f"contoh_hasil_{exp_id}.png")
    tmin, tmax = float(cfg["data"]["temp_min"]), float(cfg["data"]["temp_max"])
    scale = int(cfg["data"]["upscale_factor"])

    d = np.load(npz, allow_pickle=True)
    nama, pm, pb = d["nama"].astype(str), d["psnr_model"], d["psnr_bicubic"]
    delta = np.nan_to_num(pm - pb, nan=-999)
    order = np.argsort(delta)
    picks = [
        ("Gain terkecil", int(order[0])),
        ("Gain median", int(order[len(order) // 2])),
        ("Gain terbesar", int(order[-1])),
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location="cpu")
    mcfg = (ck.get("config") or {}).get("model", {})
    model = ResidualThermalSR(
        in_channels=ck["model_state_dict"]["head.weight"].shape[1],
        num_blocks=mcfg.get("num_residual_blocks", cfg["model"]["num_residual_blocks"]),
        features=mcfg.get("channels", cfg["model"]["channels"]),
        upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
    )
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()

    base_dir = Path(cfg["data"]["patches_dir"]) / args.split
    fig, axes = plt.subplots(len(picks), 4, figsize=(15.5, 4.0 * len(picks)))
    if len(picks) == 1:
        axes = axes[None, :]

    for r, (label, idx) in enumerate(picks):
        name = nama[idx]
        lr = np.load(base_dir / "lr" / f"{name}.npy").astype(np.float32)
        hr = np.load(base_dir / "hr" / f"{name}.npy").astype(np.float32)
        mp = base_dir / "mask" / f"{name}.npy"
        mask = np.load(mp).astype(bool) if mp.exists() else np.ones_like(hr, dtype=bool)

        # Model dilatih pada data TERNORMALISASI [0,1]; .npy menyimpan Celsius.
        span = tmax - tmin
        lr_n = (lr - tmin) / span
        hr_n = (hr - tmin) / span
        with torch.no_grad():
            t = torch.from_numpy(lr_n)[None, None].to(device)
            sr_n = model(t)[0, 0].cpu().numpy()
        bic_n = torch.nn.functional.interpolate(
            torch.from_numpy(lr_n)[None, None], scale_factor=scale,
            mode="bicubic", align_corners=False)[0, 0].numpy()
        if not np.isfinite(sr_n).all() or float(np.std(sr_n)) < 1e-6:
            raise SystemExit(f"Output model konstan/NaN pada {name} — cek normalisasi/checkpoint")

        m = calculate_metrics(sr_n, hr_n, methods=("psnr", "ssim", "mae"),
                              data_range=1.0, valid_mask=mask)
        b = calculate_metrics(bic_n, hr_n, methods=("psnr", "ssim", "mae"),
                              data_range=1.0, valid_mask=mask)

        hr_c = hr                                  # sudah Celsius
        sr_c = sr_n * span + tmin
        bic_c = bic_n * span + tmin
        lr_c = np.repeat(np.repeat(lr, scale, 0), scale, 1)
        v = hr_c[mask]
        vmin, vmax = float(np.floor(v.min())), float(np.ceil(v.max()))

        err = np.where(mask, np.abs(sr_c - hr_c), np.nan)
        emax = max(float(np.nanpercentile(err, 99)), 1e-3)

        panels = [
            (lr_c, f"Input LR {lr.shape[0]}×{lr.shape[1]} (diperbesar)", args.cmap, vmin, vmax),
            (bic_c, f"Bicubic — PSNR {b['PSNR']:.2f} dB", args.cmap, vmin, vmax),
            (sr_c, f"SR model — PSNR {m['PSNR']:.2f} dB", args.cmap, vmin, vmax),
            (err, f"|SR − HR| (p99 {emax:.2f} °C)", "magma", 0, emax),
        ]
        for c, (img, title, cmap, lo, hi) in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=7)
        axes[r, 0].set_ylabel(f"{label}\nΔ {m['PSNR'] - b['PSNR']:+.2f} dB\n{name[:26]}",
                              fontsize=8)

    fig.suptitle(f"{exp_id} — {args.split} — model vs bicubic "
                 f"(mean ΔPSNR {np.nanmean(pm - pb):+.2f} dB, {len(nama)} patch)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=115)
    print(f"Gambar: {out}")
    for label, idx in picks:
        print(f"  {label:12s} {nama[idx]:42s} model {pm[idx]:.2f} dB | bicubic {pb[idx]:.2f} dB "
              f"| Δ {pm[idx]-pb[idx]:+.2f}")


if __name__ == "__main__":
    main()