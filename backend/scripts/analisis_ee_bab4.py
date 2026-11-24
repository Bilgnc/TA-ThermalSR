"""Hitung semua statistik pendukung Bab IV untuk dataset EE (exp_004).

Menghasilkan satu berkas JSON + satu npz per-patch untuk 4 arsitektur, berisi:
  * metrik agregat (nearest/bilinear/bicubic + 4 model)
  * sebaran per tanggal (pengganti "per scene" pada dataset lama)
  * uji berpasangan Wilcoxon + rank-biserial
  * korelasi tekstur (simpangan baku patch) vs PSNR dan vs selisih
  * patch representatif (terbaik / median / terburuk)
  * biaya komputasi (dari log training bila ada)

Contoh:
    .venv/Scripts/python.exe backend/scripts/analisis_ee_bab4.py \
        --config configs/exp_004.yaml --split test \
        --out results/exp_004/analisis_bab4.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cached_dataset import CachedThermalSRDataset  # noqa: E402
from src.evaluation.evaluator import calculate_metrics  # noqa: E402
from src.models.comparison_models import build_comparison_model  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402

ARCHS = [
    ("residual", "ResidualThermalSR", "outputs/checkpoints/exp_004/best_model.pth"),
    ("edsr", "EDSR", "outputs/checkpoints/cmp_ee4c_edsr/best_model.pth"),
    ("vdsr", "VDSR", "outputs/checkpoints/cmp_ee4c_vdsr/best_model.pth"),
    ("espcn", "ESPCN", "outputs/checkpoints/cmp_ee4c_espcn/best_model.pth"),
]


def build(arch: str, ckpt_path: str, cfg: dict):
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck["model_state_dict"]
    if arch == "residual":
        m = ResidualThermalSR(
            in_channels=sd["head.weight"].shape[1],
            num_blocks=cfg["model"]["num_residual_blocks"],
            features=cfg["model"]["channels"],
            upscale_factor=cfg["model"]["upscale_factor"],
        )
    else:
        m = build_comparison_model(arch, in_channels=1,
                                   features=cfg["model"]["channels"],
                                   upscale_factor=cfg["model"]["upscale_factor"])
    m.load_state_dict(sd)
    return m, int(ck.get("epoch", 0))


def per_patch(model, ds, device, scale, tmin, tmax):
    """Metrik per patch untuk model + 3 baseline interpolasi."""
    out = {k: [] for k in ("nearest", "bilinear", "bicubic", "model")}
    for i in range(len(ds)):
        b = ds[i]
        lr, hr = b["lr"][None].to(device), b["hr"]
        with torch.no_grad():
            pred = model(lr)[0].cpu().numpy()
        outs = {
            "nearest": torch.nn.functional.interpolate(lr, scale_factor=scale, mode="nearest"),
            "bilinear": torch.nn.functional.interpolate(lr, scale_factor=scale, mode="bilinear",
                                                        align_corners=False),
            "bicubic": torch.nn.functional.interpolate(lr, scale_factor=scale, mode="bicubic",
                                                       align_corners=False),
        }
        outs = {k: v[0].cpu().numpy() for k, v in outs.items()}
        outs["model"] = pred
        h = hr[0].numpy()
        vm = b["mask"][0].numpy().astype(bool) if "mask" in b else None
        for k, arr in outs.items():
            m = calculate_metrics(arr[0], h, methods=("psnr", "ssim", "mae"),
                                  data_range=1.0, valid_mask=vm)
            out[k].append((m["PSNR"], m["SSIM"], m["MAE"]))
        if (i + 1) % 150 == 0:
            print(f"    {i+1}/{len(ds)} patch", flush=True)
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def wilcoxon_p(a, b):
    fin = np.isfinite(a) & np.isfinite(b)
    if fin.sum() < 10:
        return None, None
    try:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(a[fin], b[fin], zero_method="wilcox", alternative="two-sided")
        d = a[fin] - b[fin]
        n = d.size
        # rank-biserial dari jumlah peringkat positif/negatif
        from scipy.stats import rankdata
        r = rankdata(np.abs(d))
        rp = r[d > 0].sum()
        rn = r[d < 0].sum()
        rb = (rp - rn) / (rp + rn) if (rp + rn) else 0.0
        return float(p), float(rb)
    except Exception:
        return None, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_004.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/exp_004/analisis_bab4.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    tmin, tmax = float(cfg["data"]["temp_min"]), float(cfg["data"]["temp_max"])
    scale = int(cfg["data"]["upscale_factor"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = CachedThermalSRDataset(cfg["data"]["patches_dir"], split=args.split, use_era5=False,
                                normalize=True, temp_min=tmin, temp_max=tmax)
    if args.limit:
        ds.patches = ds.patches[: args.limit]
    names = np.asarray([p["name"] for p in ds.patches], dtype=object)
    dates = np.asarray(["_".join(n.split("_")[:2]) for n in names], dtype=object)
    print(f"{args.split}: {len(ds)} patch | {len(set(dates))} tanggal | device {device}")

    result: dict = {"meta": {"config": args.config, "split": args.split,
                             "n_patches": len(ds), "temp_min": tmin, "temp_max": tmax,
                             "scale": scale, "device": device},
                    "per_arch": {}}
    patches = {}
    t0 = time.time()
    for arch, label, ckpt in ARCHS:
        if not os.path.exists(ckpt):
            print(f"  [lewat] {label}: checkpoint tidak ada ({ckpt})")
            continue
        model, epoch = build(arch, ckpt, cfg)
        model.to(device).eval()
        pp = per_patch(model, ds, device, scale, tmin, tmax)
        patches[arch] = pp
        params = int(sum(p.numel() for p in model.parameters()))
        agg = {}
        for k, v in pp.items():
            fin = np.isfinite(v[:, 0])
            agg[k] = {"psnr_mean": float(v[fin, 0].mean()), "psnr_median": float(np.median(v[fin, 0])),
                      "ssim_mean": float(v[fin, 1].mean()), "mae_mean": float(v[fin, 2].mean()),
                      "psnr_std": float(v[fin, 0].std())}
        p, rb = wilcoxon_p(pp["model"][:, 0], pp["bicubic"][:, 0])
        d = pp["model"][:, 0] - pp["bicubic"][:, 0]
        fin = np.isfinite(d)
        agg["vs_bicubic"] = {
            "delta_mean": float(d[fin].mean()), "delta_median": float(np.median(d[fin])),
            "win_frac": float((d[fin] > 0).mean()), "n_win": int((d[fin] > 0).sum()),
            "n_lose": int((d[fin] < 0).sum()), "p_value": p, "rank_biserial": rb,
            "p1": float(np.percentile(d[fin], 1)), "p99": float(np.percentile(d[fin], 99)),
            "worst": float(d[fin].min()), "best": float(d[fin].max()),
        }
        result["per_arch"][arch] = {"label": label, "epoch": epoch, "params": params,
                                    "metrics": agg}
        print(f"  {label:18s} ep{epoch:3d} PSNR {agg['model']['psnr_mean']:7.3f} "
              f"Δ {agg['vs_bicubic']['delta_mean']:+.3f} "
              f"menang {agg['vs_bicubic']['win_frac']*100:.1f}%")

    # ---- per tanggal (pengganti per-scene) ----
    print("\nper tanggal:")
    per_date = {}
    for d_ in sorted(set(dates)):
        m = dates == d_
        sub = {arch: {k: arr[m] for k, arr in pp.items()} for arch, pp in patches.items()}
        row = {"n": int(m.sum())}
        for arch, v in sub.items():
            row[arch] = float(np.nanmean(v["model"][:, 0]))
        row["bicubic"] = float(np.nanmean(sub["residual"]["bicubic"][:, 0]))
        row["nearest"] = float(np.nanmean(sub["residual"]["nearest"][:, 0]))
        row["bilinear"] = float(np.nanmean(sub["residual"]["bilinear"][:, 0]))
        row["delta_residual"] = row["residual"] - row["bicubic"]
        per_date[d_] = row
        print(f"  {d_:22s} n={row['n']:4d} bicubic {row['bicubic']:6.2f} "
              f"model {row['residual']:6.2f} Δ {row['delta_residual']:+.3f}")
    result["per_date"] = per_date

    # ---- analisis tekstur (memakai patch HR) ----
    print("\nanalisis tekstur (sampel merata 400 patch):")
    base = Path(cfg["data"]["patches_dir"]) / args.split
    step = max(1, len(names) // 400)
    idx = list(range(0, len(names), step))[:400]
    stds = []
    for i in idx:
        hr = np.load(base / "hr" / f"{names[i]}.npy").astype(np.float32)
        stds.append(float(np.nanstd(hr)))
    stds = np.asarray(stds)
    pb = patches["residual"]["bicubic"][idx, 0]
    gain = patches["residual"]["model"][idx, 0] - pb
    try:
        from scipy.stats import spearmanr
        rho_psnr = float(spearmanr(stds, pb).statistic)
        rho_gain = float(spearmanr(stds, gain).statistic)
    except Exception:
        rho_psnr = rho_gain = None
    order = np.argsort(stds)
    q = np.array_split(order, 5)
    bins = []
    for j, part in enumerate(q, 1):
        bins.append({"group": j, "n": int(part.size),
                     "bicubic": float(np.nanmean(pb[part])),
                     "model": float(np.nanmean(patches["residual"]["model"][idx, 0][part])),
                     "delta": float(np.nanmean(gain[part]))})
    result["tekstur"] = {"n_sampel": len(idx), "rho_psnr_vs_std": rho_psnr,
                         "rho_gain_vs_std": rho_gain, "bins": bins}
    for b in bins:
        print(f"  kuintil {b['group']}: bicubic {b['bicubic']:6.2f} model {b['model']:6.2f} "
              f"Δ {b['delta']:+.2f}")
    print(f"  ρ(tekstur, PSNR bicubic) = {rho_psnr:.3f} | ρ(tekstur, Δ) = {rho_gain:.3f}")

    # ---- patch representatif ----
    pb_all = patches["residual"]["bicubic"][:, 0]
    pm_all = patches["residual"]["model"][:, 0]
    delta = pm_all - pb_all
    order = np.argsort(pb_all)
    picks = {"terburuk": int(order[0]), "median": int(order[len(order) // 2]),
             "terbaik": int(order[-1])}
    result["representatif"] = {
        k: {"nama": str(names[i]), "psnr_bicubic": float(pb_all[i]),
            "psnr_model": float(pm_all[i]), "delta": float(delta[i]),
            "ssim_bicubic": float(patches["residual"]["bicubic"][i, 1]),
            "ssim_model": float(patches["residual"]["model"][i, 1])}
        for k, i in picks.items()}

    # ---- biaya komputasi dari log training ----
    logs = {"residual": "outputs/train_exp004.log", "espcn": "outputs/train_cmp_ee4c.log",
            "edsr": "outputs/train_cmp_ee4c.log", "vdsr": "outputs/train_cmp_ee4c.log"}
    cost = {}
    for arch, log in logs.items():
        if not os.path.exists(log):
            continue
        txt = open(log, encoding="utf-8", errors="ignore").read()
        import re
        secs = [float(x) for x in re.findall(r"\| (\d+\.\d)s", txt)]
        tot = re.findall(r"Total waktu: ([\d.]+)s", txt)
        if secs:
            cost[arch] = {"s_per_epoch_median": float(np.median(secs)),
                          "s_per_epoch_min": float(min(secs)),
                          "s_per_epoch_max": float(max(secs)),
                          "total_s": float(tot[-1]) if tot else None}
    result["biaya"] = cost
    result["meta"]["elapsed_s"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    np.savez_compressed(args.out.replace(".json", "_perpatch.npz"),
                        nama=names, dates=dates,
                        **{f"{a}__{k}": v for a, pp in patches.items() for k, v in pp.items()})
    print(f"\nJSON: {args.out}")
    print(f"per-patch: {args.out.replace('.json', '_perpatch.npz')}")


if __name__ == "__main__":
    main()