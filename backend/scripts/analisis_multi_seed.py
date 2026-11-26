"""Tahap 12 — agregasi pengulangan multi-seed model utama (exp_004).

Membaca berkas evaluasi per seed dan menjawab satu pertanyaan: apakah keunggulan
+1,51 dB stabil antar-seed, atau bergantung pada satu undian inisialisasi?

Masukan (dibuat oleh evaluate_ee_patches.py):
    results/exp_004/eval_test_s42.json + per_patch_s42.npz
    results/exp_004/eval_test_s43.json + per_patch_s43.npz
    results/exp_004/eval_test_s44.json + per_patch_s44.npz

Keluaran:
    results/exp_004/multi_seed.json
    tabel ringkas di stdout

Catatan metodologis yang ditulis juga ke JSON: seluruh seed memakai split uji yang
SAMA (904 patch Jawa Timur) dan baseline bicubic yang SAMA, sehingga sebaran antar
seed mengukur sensitivitas pelatihan, bukan variasi data.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "exp_004")


def _muat(seed: int) -> dict | None:
    js = os.path.join(RES, f"eval_test_s{seed}.json")
    npz = os.path.join(RES, f"per_patch_s{seed}.npz")
    if not (os.path.exists(js) and os.path.exists(npz)):
        return None
    with open(js, encoding="utf-8") as f:
        d = json.load(f)
    pp = np.load(npz)
    m = d["model"]
    b = d["bicubic"]
    win = float(np.mean(pp["model_psnr"] > pp["bicubic_psnr"]))
    return {
        "seed": seed,
        "ckpt_epoch": d["_meta"].get("ckpt_epoch"),
        "n_patches": d["_meta"]["n_patches"],
        "psnr": m["psnr_stats"]["mean"],
        "psnr_median": m["psnr_stats"]["median"],
        "ssim": m["ssim_stats"]["mean"],
        "mae": m["mae_stats"]["mean"],
        "mae_celsius": m["mae_stats"]["mean"] * (d["_meta"]["normalization"]["temp_max"]
                                                 - d["_meta"]["normalization"]["temp_min"]),
        "psnr_bicubic": b["psnr_stats"]["mean"],
        "delta_psnr": m["psnr_stats"]["mean"] - b["psnr_stats"]["mean"],
        "win_rate_bicubic": win,
        "delta_per_patch_p1": float(np.percentile(pp["model_psnr"] - pp["bicubic_psnr"], 1)),
        "delta_per_patch_min": float((pp["model_psnr"] - pp["bicubic_psnr"]).min()),
    }


def main() -> int:
    seed_tersedia = []
    for js in sorted(glob.glob(os.path.join(RES, "eval_test_s*.json"))):
        m = re.search(r"eval_test_s(\d+)\.json$", js)
        if m:
            seed_tersedia.append(int(m.group(1)))

    baris = [r for r in (_muat(s) for s in seed_tersedia) if r]
    if len(baris) < 2:
        print(f"butuh minimal 2 seed, tersedia {len(baris)}: {seed_tersedia}")
        return 1

    psnr = np.array([r["psnr"] for r in baris])
    delta = np.array([r["delta_psnr"] for r in baris])
    ssim = np.array([r["ssim"] for r in baris])
    mae = np.array([r["mae_celsius"] for r in baris])
    win = np.array([r["win_rate_bicubic"] for r in baris])

    def _stat(v: np.ndarray) -> dict:
        # std sampel (ddof=1): tiga seed adalah sampel, bukan populasi
        return {"mean": float(v.mean()),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max()),
                "rentang": float(v.max() - v.min())}

    ringkas = {
        "n_seed": len(baris),
        "seeds": [r["seed"] for r in baris],
        "split": "test (Jawa Timur, 904 patch) — sama untuk semua seed",
        "psnr": _stat(psnr),
        "delta_psnr_vs_bicubic": _stat(delta),
        "ssim": _stat(ssim),
        "mae_celsius": _stat(mae),
        "win_rate_vs_bicubic": _stat(win),
        "bicubic_psnr": float(np.mean([r["psnr_bicubic"] for r in baris])),
        "per_seed": baris,
    }

    print("=" * 78)
    print(f"PENGULANGAN MULTI-SEED — model utama (exp_004), {len(baris)} seed")
    print("=" * 78)
    print(f"{'seed':>5} {'epoch':>6} {'PSNR':>8} {'Δ bicubic':>10} "
          f"{'SSIM':>8} {'MAE°C':>7} {'win':>7} {'Δp1':>7}")
    for r in baris:
        print(f"{r['seed']:>5} {str(r['ckpt_epoch']):>6} {r['psnr']:>8.3f} "
              f"{r['delta_psnr']:>+10.3f} {r['ssim']:>8.4f} {r['mae_celsius']:>7.4f} "
              f"{r['win_rate_bicubic']*100:>6.1f}% {r['delta_per_patch_p1']:>+7.2f}")
    print("-" * 78)
    print(f"{'rata-rata':>12} {psnr.mean():>8.3f} {delta.mean():>+10.3f} "
          f"{ssim.mean():>8.4f} {mae.mean():>7.4f} {win.mean()*100:>6.1f}%")
    print(f"{'std (ddof=1)':>12} {psnr.std(ddof=1):>8.3f} {delta.std(ddof=1):>+10.3f} "
          f"{ssim.std(ddof=1):>8.4f} {mae.std(ddof=1):>7.4f} {win.std(ddof=1)*100:>6.1f}%")
    print("-" * 78)
    print(f"rentang PSNR antar-seed : {psnr.max() - psnr.min():.3f} dB "
          f"({psnr.min():.3f}–{psnr.max():.3f})")
    print(f"delta terendah          : {delta.min():+.3f} dB "
          f"({'MASIH LEBIH BAIK' if delta.min() > 0 else 'ADA SEED KALAH'} dari bicubic)")
    print(f"baseline bicubic        : {ringkas['bicubic_psnr']:.3f} dB (tetap, tanpa pelatihan)")

    out = os.path.join(RES, "multi_seed.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ringkas, f, indent=2)
    print(f"\nJSON: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
