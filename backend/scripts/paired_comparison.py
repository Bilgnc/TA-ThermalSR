"""Perbandingan BERPASANGAN antar model pada patch yang sama.

Kenapa perlu: PSNR rata-rata saja tidak cukup untuk klaim "model A lebih baik
dari B" — beda 0,26 dB bisa saja tidak bermakna secara statistik. Dengan
menghitung metrik per patch untuk SEMUA model pada patch yang sama, kita bisa
melakukan uji berpasangan (Wilcoxon + t-test) dan melaporkan effect size serta
win-rate. Ini yang membuat angka "konkret", bukan jumlah modelnya.

Protokol: identik dengan backend/scripts/evaluate_final.py — data ternormalisasi
[0,1], data_range=1.0, bicubic via interpolate(LR, mode='bicubic').

Usage:
    python backend/scripts/paired_comparison.py --limit 6000
    python backend/scripts/paired_comparison.py                 # seluruh val (26.256)
    python backend/scripts/paired_comparison.py --methods main edsr espcn --include-vdsr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset   # noqa: E402
from src.evaluation.evaluator import calculate_metrics       # noqa: E402
from src.models.comparison_models import EDSR, ESPCN, VDSR   # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402

CKPTS = {
    "main": "outputs/checkpoints/best_model.pth",
    "espcn": "outputs/checkpoints/cmp_espcn/best_model.pth",
    "edsr": "outputs/checkpoints/cmp_edsr/best_model.pth",
    "vdsr": "outputs/checkpoints/cmp_vdsr/best_model.pth",
}


def build_main(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    cfg = (ck.get("config") or {}).get("model", {}) or {}
    model = ResidualThermalSR(
        in_channels=int(sd["head.weight"].shape[1]),
        num_blocks=int(cfg.get("num_residual_blocks", 8)),
        features=int(cfg.get("channels", 64)),
        upscale_factor=int(cfg.get("upscale_factor", 4)),
    )
    model.load_state_dict(sd)
    return model, {"epoch": ck.get("epoch"),
                   "params": sum(p.numel() for p in model.parameters())}


def build_comparison(arch: str, ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    cls = {"espcn": ESPCN, "edsr": EDSR, "vdsr": VDSR}[arch]
    model = cls()
    model.load_state_dict(sd)
    return model, {"epoch": ck.get("epoch"),
                   "params": sum(p.numel() for p in model.parameters())}


def wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Uji Wilcoxon signed-rank (berpasangan) + effect size rank-biserial."""
    try:
        from scipy.stats import wilcoxon as _wilcoxon
    except Exception:
        return {"error": "scipy tidak tersedia"}
    diff = a - b
    nz = diff[diff != 0]
    if nz.size < 10:
        return {"n_nonzero": int(nz.size), "p_value": None,
                "note": "terlalu sedikit pasangan berbeda"}
    stat, p = _wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    # rank-biserial correlation sebagai effect size (robust, non-parametrik)
    ranks = np.argsort(np.argsort(np.abs(diff))) + 1.0
    r_pos = ranks[diff > 0].sum()
    r_neg = ranks[diff < 0].sum()
    r_rb = float((r_pos - r_neg) / (r_pos + r_neg)) if (r_pos + r_neg) else 0.0
    return {
        "statistic": float(stat), "p_value": float(p), "n_pairs": int(diff.size),
        "n_nonzero": int(nz.size), "rank_biserial": r_rb,
        "median_diff_db": float(np.median(diff)),
        "mean_diff_db": float(np.mean(diff)),
    }


def paired_summary(a: np.ndarray, b: np.ndarray, label_a: str, label_b: str) -> dict:
    # Nilai tak hingga (PSNR inf pada patch konstan) merusak mean/CI/uji:
    # satu inf membuat mean = -inf dan CI = nan. Hanya pasangan berhingga yang
    # dihitung; jumlah yang dibuang dicatat supaya tidak hilang dari laporan.
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    finit = np.isfinite(a) & np.isfinite(b)
    n_dibuang = int((~finit).sum())
    a, b = a[finit], b[finit]
    diff = a - b
    n = diff.size
    if n == 0:
        return {"pair": f"{label_a} vs {label_b}", "n_patches": 0,
                "n_nonfinite_dibuang": n_dibuang,
                "mean_diff_db": float("nan"), "median_diff_db": float("nan"),
                "ci95_diff_db": [float("nan"), float("nan")],
                "win_rate_a_over_b": float("nan"), "tie_rate": float("nan"),
                "wilcoxon": {"p_value": None, "note": "semua pasangan tak hingga"}}
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    ci = (mean - 1.96 * se, mean + 1.96 * se)
    w = wilcoxon(a, b)
    return {
        "pair": f"{label_a} vs {label_b}",
        "n_patches": int(n),
        "n_nonfinite_dibuang": n_dibuang,
        "mean_psnr_a": float(a.mean()), "mean_psnr_b": float(b.mean()),
        "mean_diff_db": mean,
        "median_diff_db": float(np.median(diff)),
        "ci95_diff_db": [float(ci[0]), float(ci[1])],
        "win_rate_a_over_b": float((diff > 0).mean()),
        "tie_rate": float((diff == 0).mean()),
        "wilcoxon": w,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Perbandingan berpasangan antar model")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None,
                    help="Batasi jumlah patch (None = seluruh split)")
    ap.add_argument("--patches", default="dataset/processed/patches")
    ap.add_argument("--methods", nargs="+", default=["main", "edsr", "espcn"],
                    choices=["main", "edsr", "espcn", "vdsr"])
    ap.add_argument("--include-vdsr", action="store_true",
                    help="Ikutkan VDSR (diketahui tidak konvergen — untuk bukti)")
    ap.add_argument("--packed", default=None,
                    help="Folder dataset terpak (pack_dataset.py) — memuat jauh lebih cepat.")
    ap.add_argument("--ckpt-main", default=None, help="Override checkpoint model utama.")
    ap.add_argument("--ckpt-edsr", default=None, help="Override checkpoint EDSR.")
    ap.add_argument("--ckpt-espcn", default=None, help="Override checkpoint ESPCN.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-per-patch", action="store_true",
                    help="Simpan PSNR per patch ke .npz (dipakai grafik distribusi "
                         "uji berpasangan; JSON tetap ringkas)")
    args = ap.parse_args()

    # Override checkpoint (dataset baru memakai checkpoint baru)
    for _k, _v in (("main", args.ckpt_main), ("edsr", args.ckpt_edsr),
                   ("espcn", args.ckpt_espcn)):
        if _v:
            CKPTS[_k] = _v

    methods = list(args.methods)
    if args.include_vdsr and "vdsr" not in methods:
        methods.append("vdsr")
    args.out = args.out or f"results/metrics/paired_comparison_{args.split}" \
                           f"{'_subset%d' % args.limit if args.limit else ''}.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    models = {}
    meta = {}
    for m in methods:
        path = CKPTS[m]
        if not os.path.exists(path):
            print(f"[SKIP] {m}: checkpoint tidak ada ({path})")
            continue
        mdl, info = (build_main(path) if m == "main"
                     else build_comparison(m, path))
        mdl.to(device).eval()
        models[m] = mdl
        meta[m] = info
        print(f"  {m:<6} epoch={info['epoch']} params={info['params']:,}")

    if "main" not in models:
        raise SystemExit("checkpoint model utama tidak ada")

    if args.packed:
        from src.data.cached_dataset import PackedPatchDataset
        ds = PackedPatchDataset(args.packed, split=args.split, normalize=True,
                                temp_min=-10.0, temp_max=100.0)
    else:
        ds = CachedThermalSRDataset(args.patches, split=args.split, use_era5=False,
                                    normalize=True, temp_min=-10.0, temp_max=100.0)
    if args.limit and hasattr(ds, "patches"):
        ds.patches = ds.patches[: args.limit]
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"Patches: {len(ds)} (split {args.split})")

    names = ["nearest", "bilinear", "bicubic"] + list(models)
    per_patch = {n: [] for n in names}

    t0 = time.time()
    with torch.no_grad():
        for b in loader:
            lr = b["lr"].to(device)
            hr = b["hr"].to(device)
            msk = b.get("mask") if isinstance(b, dict) else None
            outs = {
                "nearest": F.interpolate(lr, scale_factor=4, mode="nearest"),
                "bilinear": F.interpolate(lr, scale_factor=4, mode="bilinear",
                                          align_corners=False),
                "bicubic": F.interpolate(lr, scale_factor=4, mode="bicubic",
                                         align_corners=False),
            }
            for n, mdl in models.items():
                outs[n] = mdl(lr)

            for n, out in outs.items():
                p = out.cpu().numpy()
                h = hr.cpu().numpy()
                for i in range(p.shape[0]):
                    vm_i = msk[i, 0].numpy() if msk is not None else None
                    m = calculate_metrics(p[i, 0], h[i, 0], methods=("psnr", "ssim", "mae"),
                                          data_range=1.0, valid_mask=vm_i)
                    per_patch[n].append((m["PSNR"], m["SSIM"], m["MAE"]))
    elapsed = time.time() - t0

    arr = {n: np.array(v, dtype=np.float64) for n, v in per_patch.items()}
    res = {
        "_meta": {
            "split": args.split, "n_patches": len(ds), "device": device,
            "elapsed_s": round(elapsed, 1),
            "protocol": "identik evaluate_final.py (normalized [0,1], data_range=1.0)",
            "checkpoints": meta, "methods": list(arr),
            "limit": args.limit,
        },
        # Rata-rata hanya dari nilai hingga: PSNR inf pada patch konstan membuat
        # mean = inf dan std = nan (nearest/bilinear/bicubic kena).
        "means": {n: {
            "PSNR_mean": float(a[np.isfinite(a[:, 0]), 0].mean()),
            "PSNR_std": float(a[np.isfinite(a[:, 0]), 0].std()),
            "PSNR_n_nonfinite": int((~np.isfinite(a[:, 0])).sum()),
            "SSIM_mean": float(a[np.isfinite(a[:, 1]), 1].mean()),
            "MAE_mean": float(a[np.isfinite(a[:, 2]), 2].mean()),
        } for n, a in arr.items()},
        "comparisons": [],
    }

    # semua model vs bicubic (baseline) + main vs tiap model lain
    pairs = [(n, "bicubic") for n in arr if n != "bicubic"]
    pairs += [("main", n) for n in arr if n not in ("bicubic", "main")]
    for a_name, b_name in pairs:
        res["comparisons"].append(paired_summary(
            arr[a_name][:, 0], arr[b_name][:, 0], a_name, b_name))

    res["_meta"]["n_patches"] = len(ds)

    if args.dump_per_patch:
        npz_path = os.path.splitext(args.out)[0] + "_per_patch.npz"
        np.savez_compressed(
            npz_path,
            **{f"psnr_{n}": arr[n][:, 0] for n in arr},
            **{f"ssim_{n}": arr[n][:, 1] for n in arr},
            **{f"mae_{n}": arr[n][:, 2] for n in arr},
        )
        res["_meta"]["per_patch_npz"] = npz_path
        print(f"Per-patch disimpan: {npz_path}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    print(f"\n=== PERBANDINGAN BERPASANGAN ({len(ds)} patch, {elapsed:.0f}s) ===")
    print(f"{'metode':<9}{'PSNR':>9}{'±':>7}   {'SSIM':>7}   {'MAE':>8}")
    for n, s in res["means"].items():
        print(f"{n:<9}{s['PSNR_mean']:>9.3f}{s['PSNR_std']:>7.2f}   "
              f"{s['SSIM_mean']:>7.4f}   {s['MAE_mean']:>8.5f}")
    print(f"\n{'pasangan':<22}{'Δ mean':>9}{'Δ median':>10}{'win%':>7}{'p(Wilcoxon)':>13}{'r_rb':>8}")
    for c in res["comparisons"]:
        w = c["wilcoxon"]
        p = w.get("p_value")
        print(f"{c['pair']:<22}{c['mean_diff_db']:>+9.3f}{c['median_diff_db']:>+10.3f}"
              f"{c['win_rate_a_over_b']*100:>6.1f}%"
              f"{(f'{p:.2e}' if p is not None else 'n/a'):>13}"
              f"{w.get('rank_biserial', 0.0):>8.3f}")
    print(f"\nDisimpan: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())