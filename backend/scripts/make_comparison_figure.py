"""Bangun gambar perbandingan visual antar-model (gaya Fig. 1 SRCNN/TPAMI).

Meniru gaya yang lazim di paper SR: satu baris per contoh citra, satu kolom per
metode, setiap panel diberi label PSNR/SSIM, dan ada **inset zoom** di sudut
untuk memperlihatkan detail. Semua metode diuji pada **patch yang sama**
(protokol identik `evaluate_final.py`: ternormalisasi [0,1], data_range=1.0).

Usage:
    python backend/scripts/make_comparison_figure.py                  # 3 contoh, semua model
    python backend/scripts/make_comparison_figure.py --n-examples 4 --pool 4000
    python backend/scripts/make_comparison_figure.py --cmap inferno --no-zoom
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset        # noqa: E402
from src.evaluation.evaluator import calculate_metrics            # noqa: E402
from src.models.comparison_models import EDSR, ESPCN, VDSR        # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR      # noqa: E402

CKPT = {
    # Default protokol QA_PIXEL (DEC-016); bisa ditimpa lewat --ckpt-*.
    "Ours (ResidualThermalSR)": "outputs/checkpoints_qa/best_model.pth",
    "ESPCN": "outputs/checkpoints_cmp_espcn_qa/best_model.pth",
    "EDSR": "outputs/checkpoints_cmp_edsr_qa/best_model.pth",
    "VDSR": "outputs/checkpoints/_archive/cmp_vdsr_smoke_3ep_collapsed/best_model.pth",
}


def load_models(names, device):
    models = {}
    for name in names:
        path = CKPT[name]
        if not os.path.exists(path):
            print(f"[SKIP] {name}: checkpoint tidak ada")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"]
        if name.startswith("Ours"):
            cfg = (ck.get("config") or {}).get("model", {}) or {}
            m = ResidualThermalSR(
                in_channels=int(sd["head.weight"].shape[1]),
                num_blocks=int(cfg.get("num_residual_blocks", 8)),
                features=int(cfg.get("channels", 64)),
                upscale_factor=int(cfg.get("upscale_factor", 4)))
        elif name == "ESPCN":
            m = ESPCN()
        elif name == "EDSR":
            m = EDSR()
        else:
            m = VDSR()
        m.load_state_dict(sd)
        m.to(device).eval()
        models[name] = m
        print(f"  {name:<26} ckpt epoch={ck.get('epoch')}")
    return models


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--patches", default="dataset/processed/patches")
    ap.add_argument("--pool", type=int, default=3000,
                    help="Jumlah patch yang dipindai untuk memilih contoh")
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--temp-min", type=float, default=-10.0)
    ap.add_argument("--temp-max", type=float, default=100.0)
    ap.add_argument("--cmap", default="gray", choices=["gray", "inferno"])
    ap.add_argument("--zoom", dest="zoom", action="store_true", default=True)
    ap.add_argument("--no-zoom", dest="zoom", action="store_false")
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--spread", dest="spread", action="store_true", default=True,
                    help="Ambil contoh tersebar di seluruh split (bukan hanya awal)")
    ap.add_argument("--no-spread", dest="spread", action="store_false")
    ap.add_argument("--min-bicubic-psnr", type=float, default=30.0,
                    help="Buang patch degeneratif: contoh hanya diambil bila baseline "
                         "bicubic >= nilai ini (menghindari panel yang tidak informatif)")
    ap.add_argument("--ckpt-main", default=None,
                    help="Override checkpoint model utama (dataset baru).")
    ap.add_argument("--ckpt-edsr", default=None)
    ap.add_argument("--ckpt-espcn", default=None)
    ap.add_argument("--include-vdsr", action="store_true",
                    help="Ikutkan VDSR (checkpoint arsip yang collapsed — hanya untuk bukti)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Override checkpoint: dataset bicubic memakai checkpoint baru, bukan yang
    # tertulis di CKPT (path lama, dataset subsampling).
    for _k, _v in (("Ours (ResidualThermalSR)", args.ckpt_main),
                   ("ESPCN", args.ckpt_espcn), ("EDSR", args.ckpt_edsr)):
        if _v:
            CKPT[_k] = _v

    names = ["Ours (ResidualThermalSR)", "ESPCN", "EDSR"]
    if args.include_vdsr:
        names.append("VDSR")
    print("Memuat model:")
    models = load_models(names, device)
    if "Ours (ResidualThermalSR)" not in models:
        raise SystemExit("checkpoint model utama tidak ada")

    ds = CachedThermalSRDataset(args.patches, split=args.split, use_era5=False,
                                normalize=True, temp_min=args.temp_min,
                                temp_max=args.temp_max)
    if args.pool and args.pool < len(ds.patches):
        if args.spread:                      # sebar merata: banyak scene terwakili
            step = max(1, len(ds.patches) // args.pool)
            ds.patches = ds.patches[::step][: args.pool]
        else:
            ds.patches = ds.patches[: args.pool]
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    print(f"Memindai {len(ds)} patch untuk memilih {args.n_examples} contoh…")

    methods = ["HR (acuan)", "Bicubic", "Bilinear"] + list(models)
    patch_names = [p.get("name", f"patch_{i}") if isinstance(p, dict) else
                   os.path.basename(str(p)) for i, p in enumerate(ds.patches)]
    rows = []
    with torch.no_grad():
        for b in loader:
            lr = b["lr"].to(device)
            hr = b["hr"].to(device)
            outs = {
                "Bicubic": F.interpolate(lr, scale_factor=4, mode="bicubic",
                                         align_corners=False),
                "Bilinear": F.interpolate(lr, scale_factor=4, mode="bilinear",
                                          align_corners=False),
            }
            for n, m in models.items():
                outs[n] = m(lr)
            hp = hr.cpu().numpy()
            for i in range(hp.shape[0]):
                # HANYA metrik yang disimpan di tahap pemindaian: menyimpan
                # prediksi 96x96 untuk ribuan patch x 4 model = beberapa GB
                # (kejadian nyata: OOM di pool 5.000). Citra dirender ulang
                # hanya untuk patch terpilih pada tahap kedua.
                _idx = len(rows) + i
                rec = {"name": patch_names[_idx] if _idx < len(patch_names)
                       else f"patch_{_idx}", "metrics": {}, "index": _idx}
                for n, o in outs.items():
                    rec["metrics"][n] = calculate_metrics(
                        o.cpu().numpy()[i, 0], hp[i, 0],
                        methods=("psnr", "ssim", "mae"), data_range=1.0)
                rec["metrics"]["HR (acuan)"] = {"PSNR": float("inf"),
                                                "SSIM": 1.0, "MAE": 0.0}
                rows.append(rec)

    ours = "Ours (ResidualThermalSR)"
    keep = np.array([r["metrics"]["Bicubic"]["PSNR"] >= args.min_bicubic_psnr
                     for r in rows])
    if (~keep).any():
        print(f"  {int((~keep).sum())} patch degeneratif dibuang "
              f"(bicubic < {args.min_bicubic_psnr} dB)")
    psnr_ours = np.array([r["metrics"][ours]["PSNR"] for r in rows])
    order = np.argsort(psnr_ours[keep]) if keep.any() else np.argsort(psnr_ours)
    order = np.arange(len(rows))[keep][order] if keep.any() else order
    n = args.n_examples
    picks = {
        "kasus terbaik (PSNR utama tertinggi)": order[-1],
        "kasus median": order[len(order) // 2],
        "kasus terburuk (PSNR utama terendah)": order[0],
    }
    if n > 3:
        extra = np.linspace(0, len(order) - 1, n - 3).astype(int)
        for k, idx in enumerate(extra, 1):
            picks[f"kasus tambahan #{k} (persentil {100*idx/len(order):.0f})"] = order[idx]
    picks = dict(list(picks.items())[:n])

    # --- Tahap 2: render HANYA patch terpilih (memori aman) ---
    print("Merender patch terpilih…")
    with torch.no_grad():
        for lbl, ix in picks.items():
            sample = ds[int(ix)]
            lr1 = sample["lr"].unsqueeze(0).to(device)
            rows[int(ix)]["hr"] = sample["hr"].numpy()[0]
            rows[int(ix)]["pred"] = {
                "Bicubic": F.interpolate(lr1, scale_factor=4, mode="bicubic",
                                         align_corners=False).cpu().numpy()[0, 0],
                "Bilinear": F.interpolate(lr1, scale_factor=4, mode="bilinear",
                                          align_corners=False).cpu().numpy()[0, 0],
            }
            for n2, m2 in models.items():
                rows[int(ix)]["pred"][n2] = m2(lr1).cpu().numpy()[0, 0]

    span = args.temp_max - args.temp_min

    def to_celsius(x):
        return x * span + args.temp_min

    ncol = len(methods)
    fig, axes = plt.subplots(len(picks), ncol + 1,
                             figsize=(2.75 * ncol + 0.6, 2.65 * len(picks)),
                             dpi=args.dpi,
                             gridspec_kw={"width_ratios": [1] * ncol + [0.07]})
    axes = np.atleast_2d(axes)
    if axes.shape[0] != len(picks):
        axes = axes.reshape(len(picks), ncol + 1)

    # Normalisasi PER BARIS. Patch pada baris yang sama punya rentang suhu
    # sempit (kadang < 1 °C) dan berbeda antar kasus; skala global membuat
    # baris bersuhu rendah tampak hitam total. Setiap baris memakai persentil
    # 2–98 dari HR baris itu dan colorbar-nya sendiri, sehingga kontras terlihat
    # tanpa menipu: rentang tiap baris tercetak di atas colorbar.
    for ri, (label, idx) in enumerate(picks.items()):
        rec = rows[idx]
        hr_c = to_celsius(rec["hr"])
        _row = hr_c[np.isfinite(hr_c)]
        if _row.size == 0:
            raise SystemExit("semua piksel HR tak hingga; periksa dataset")
        vmin, vmax = float(np.percentile(_row, 2)), float(np.percentile(_row, 98))
        if vmax - vmin < 0.5:
            vmin, vmax = vmin - 0.5, vmax + 0.5
        print(f"  ({chr(97 + ri)}) rentang {vmin:.1f}–{vmax:.1f} °C")
        for ci, meth in enumerate(methods):
            ax = axes[ri, ci]
            if meth == "HR (acuan)":
                img = hr_c
            else:
                img = to_celsius(rec["pred"][meth])
            # interpolation="nearest": patch hanya 96x96 px; penskalaan halus
            # membuat panel tampak blur. Nearest memperlihatkan detail asli.
            ax.imshow(img, cmap=args.cmap, vmin=vmin, vmax=vmax,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            met = rec["metrics"][meth]
            if meth == "HR (acuan)":
                ax.set_title(f"{meth}\n(referensi, tanpa nilai)", fontsize=8.5, pad=3)
            else:
                ax.set_title(f"{meth}\nPSNR {met['PSNR']:.2f} dB · SSIM {met['SSIM']:.4f}",
                             fontsize=8.5, pad=3)
            if args.zoom:
                h, w = img.shape
                cs = max(12, h // 5)                 # luas area yang di-zoom
                y0, x0 = (h - cs) // 2, (w - cs) // 2
                crop = img[y0:y0 + cs, x0:x0 + cs]
                axin = ax.inset_axes([0.60, 0.02, 0.38, 0.38], zorder=5)
                axin.imshow(crop, cmap=args.cmap, vmin=vmin, vmax=vmax,
                            interpolation="nearest")
                axin.set_xticks([]); axin.set_yticks([])
                for s in axin.spines.values():
                    s.set_edgecolor("red"); s.set_linewidth(1.2)
                # kotak penanda area + garis penghubung ke inset (gaya paper SR)
                ax.indicate_inset_zoom(axin, edgecolor="red", linewidth=1.0,
                                       alpha=0.85)
            if ci == 0:
                ax.set_ylabel(f"({chr(97 + ri)}) " + label.replace(" (", "\n("),
                              fontsize=9.5)
        cax = axes[ri, ncol]
        cbar = fig.colorbar(plt.cm.ScalarMappable(
            cmap=args.cmap, norm=plt.Normalize(vmin, vmax)), cax=cax)
        cbar.ax.tick_params(labelsize=7)
        cbar.set_label("°C", fontsize=7)
        cbar.ax.set_title(f"{vmin:.1f}–{vmax:.1f}", fontsize=7, pad=4)

    zoom_note = (" · kotak merah = area diperbesar (inset)" if args.zoom else "")
    fig.suptitle("Perbandingan kualitatif super-resolution 4× citra termal "
                 f"(Landsat ST_B10, split {args.split})\n"
                 "nilai PSNR/SSIM dihitung pada patch yang sama"
                 f"{zoom_note} · skala warna per baris (persentil 2–98, lihat colorbar)",
                 fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = os.path.join(args.outdir, f"perbandingan_visual_4x_{args.split}_{stamp}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # jejak angka per panel (agar gambar bisa ditelusuri)
    trace = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "split": args.split, "pool_scanned": len(ds),
        "protocol": "identik evaluate_final.py (normalized [0,1], data_range=1.0)",
        "cmap": args.cmap, "temp_min": args.temp_min, "temp_max": args.temp_max,
        "examples": [{"label": lbl, "patch": rows[int(ix)]["name"],
                      "metrics": {m: {k: (None if np.isinf(v) else float(v))
                                      for k, v in rows[int(ix)]["metrics"][m].items()}
                                  for m in methods}}
                     for lbl, ix in picks.items()],
        "figure": png,
    }
    jp = os.path.join(args.outdir, f"perbandingan_visual_4x_{args.split}_{stamp}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)

    print("\n=== RINGKASAN PATCH TERPILIH ===")
    for lbl, ix in picks.items():
        r = rows[int(ix)]
        line = " | ".join(f"{m}: {r['metrics'][m]['PSNR']:.2f} dB" for m in methods
                          if m != "HR (acuan)")
        print(f"  {lbl}\n     patch {r['name']}\n     {line}")
    print(f"\nGambar: {png}\nJejak : {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())