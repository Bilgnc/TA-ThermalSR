"""Bangun diagram arsitektur ResidualThermalSR (gambar siap-paper).

Diagram digambar dari struktur kode NYATA `backend/src/models/residual_thermal_sr.py`
(head → residual blocks → PixelShuffle → residual head → penjumlahan basis bicubic),
bukan ilustrasi umum. Angka parameter dibaca dari checkpoint model utama.

Usage:
    python backend/scripts/make_architecture_diagram.py
    python backend/scripts/make_architecture_diagram.py --ckpt outputs/checkpoints/best_model.pth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints/best_model.pth")
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    import torch

    from src.models.residual_thermal_sr import ResidualThermalSR

    # --- Baca konfigurasi & jumlah parameter dari checkpoint asli ---
    cfg, n_params, epoch = {}, None, None
    if os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = (ck.get("config") or {}).get("model", {}) or {}
        epoch = ck.get("epoch")
        sd = ck["model_state_dict"]
        in_ch = int(sd["head.weight"].shape[1])
        model = ResidualThermalSR(
            in_channels=in_ch,
            num_blocks=int(cfg.get("num_residual_blocks", 8)),
            features=int(cfg.get("channels", 64)),
            upscale_factor=int(cfg.get("upscale_factor", 4)))
        model.load_state_dict(sd)
        n_params = sum(p.numel() for p in model.parameters())
    else:
        in_ch, model, cfg = 1, None, {}
        print("[WARN] checkpoint tidak ada — pakai nilai default config")

    blocks = int(cfg.get("num_residual_blocks", 8))
    feats = int(cfg.get("channels", 64))
    scale = int(cfg.get("upscale_factor", 4))
    scale_r = float(getattr(model, "residual_scale", 0.06) if model else 0.06)
    ptest = f"{n_params:,}".replace(",", ".") if n_params else "1.182.913"

    W, H = 15.0, 5.4
    fig, ax = plt.subplots(figsize=(W, H), dpi=args.dpi)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f0fe", ec="#1a56db", fs=8.5, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=1.1, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=weight, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#334155", style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=11, linewidth=1.1,
                                     color=color, linestyle=ls,
                                     shrinkA=0, shrinkB=0))

    ytop = 3.5
    hb = 0.95

    # --- cabang utama (atas) ---
    box(0.25, ytop, 1.9, hb, f"Input LR\n{24 if scale == 4 else 32}×{24 if scale == 4 else 32} px\n({in_ch} kanal suhu)")
    arrow(2.15, ytop + hb / 2, 2.55, ytop + hb / 2)
    box(2.55, ytop, 1.95, hb, f"Konv 3×3\n{in_ch} → {feats}\n+ ReLU")
    arrow(4.5, ytop + hb / 2, 4.9, ytop + hb / 2)
    box(4.9, ytop, 2.45, hb, f"{blocks}× Residual Block\nKonv3×3–ReLU–Konv3×3\n+ short skip connection",
        fc="#fef3c7", ec="#b45309")
    arrow(7.35, ytop + hb / 2, 7.75, ytop + hb / 2)
    box(7.75, ytop, 2.35, hb, f"Konv 3×3 {feats}→{feats*scale*scale}\n+ PixelShuffle({scale})\n(upsampling akhir)",
        fc="#dcfce7", ec="#15803d")
    arrow(10.1, ytop + hb / 2, 10.5, ytop + hb / 2)
    box(10.5, ytop, 1.9, hb, f"Konv 3×3\n{feats} → 1\n(residual head)")
    arrow(12.4, ytop + hb / 2, 12.8, ytop + hb / 2)
    box(12.8, ytop, 1.95, hb, f"Koreksi\n{scale_r:.2f} · tanh(·)", fc="#fee2e2", ec="#b91c1c")

    # --- cabang basis bicubic (bawah) ---
    ybot = 1.55
    box(12.8, ybot, 1.95, hb, f"Basis\nbicubic {scale}×\n({96 if scale == 4 else 128}×{96 if scale == 4 else 128})",
        fc="#f1f5f9", ec="#475569")
    # panah dari input ke cabang basis
    ax.add_patch(FancyArrowPatch((1.2, ytop), (1.2, ybot + hb / 2),
                                 arrowstyle="-", linewidth=1.0, color="#475569",
                                 linestyle=(0, (4, 3))))
    ax.add_patch(FancyArrowPatch((1.2, ybot + hb / 2), (12.8, ybot + hb / 2),
                                 arrowstyle="-", linewidth=1.0, color="#475569",
                                 linestyle=(0, (4, 3))))
    ax.text(6.9, ybot + hb / 2 + 0.12,
            "input LR 1 kanal di-upsample bicubic sebagai BASIS (rute lompat)",
            fontsize=8, color="#475569", ha="center")

    # --- penjumlahan + output ---
    box(11.6, 2.5, 1.35, 0.9, "⊕", fc="#e0e7ff", ec="#4338ca", fs=15, weight="bold")
    ax.add_patch(FancyArrowPatch((13.75, ytop), (12.95, 2.95), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.1, color="#b91c1c"))
    ax.add_patch(FancyArrowPatch((13.75, ybot + hb), (12.95, 2.95), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.1, color="#475569"))
    box(6.0, 2.5, 2.3, 0.9, f"Clamp [0, 1]\n→ Output SR\n{96 if scale == 4 else 128}×{96 if scale == 4 else 128} px",
        fc="#e8f0fe", ec="#1a56db")
    arrow(11.6, 2.95, 8.3, 2.95)

    ax.text(0.25, 4.85, "ResidualThermalSR — Residual CNN + PixelShuffle (basis bicubic + koreksi terbatas)",
            fontsize=11.5, fontweight="bold")
    ax.text(0.25, 4.55,
            f"{ptest} parameter · upscale {scale}× · checkpoint terbaik (epoch {epoch}) · loss komposit (MAE + MSE + gradien)",
            fontsize=8.8, color="#334155")
    ax.text(0.25, 0.55,
            "Head residual di-inisialisasi NOL: pada epoch 0 keluaran model identik dengan baseline bicubic, "
            "lalu model hanya mempelajari koreksi (dibatasi tanh × 0,06) — mencegah kolaps dan\n"
            "membuat perbandingan vs bicubic apples-to-apples. Paralel konseptual dengan 'PreNet' pada "
            "CS-Diffusion (Chen dkk., 2024) yang juga menyempurnakan masukan hasil interpolasi bicubic.",
            fontsize=8, color="#334155")

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = os.path.join(args.outdir, f"arsitektur_residual_thermal_sr_{stamp}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    meta = {"generated_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": args.ckpt, "ckpt_epoch": epoch,
            "in_channels": in_ch, "num_residual_blocks": blocks,
            "features": feats, "upscale_factor": scale,
            "residual_scale": scale_r, "n_params": n_params,
            "source_of_truth": "backend/src/models/residual_thermal_sr.py (forward)",
            "figure": png}
    jp = os.path.join(args.outdir, f"arsitektur_residual_thermal_sr_{stamp}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Diagram : {png}")
    print(f"Metadata: {jp}")
    print(f"Parameter: {ptest} | blocks={blocks} | features={feats} | scale={scale}× "
          f"| residual_scale={scale_r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())