"""Analisis pengaruh tekstur patch terhadap PSNR (masukan untuk Bab IV §4.5).

Menjawab pertanyaan: apakah angka PSNR tinggi ditopang patch halus (mis. awan)?
Keluaran: results/metrics/analisis_tekstur.json
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

TAG = "qa" if os.path.exists("results/metrics/per_patch_qa_val.npz") else "bicubic"
NPZ = f"results/metrics/per_patch_{TAG}_val.npz"
HR_DIR = f"dataset/processed/patches_{TAG}/val/hr" if TAG == "bicubic" else "dataset/processed/patches_qa/val/hr"
OUT = f"results/metrics/analisis_tekstur_{TAG}.json" if TAG == "qa" else "results/metrics/analisis_tekstur.json"
N_SAMPEL = 2000


def main() -> None:
    d = np.load(NPZ, allow_pickle=True)
    nama = d["nama"].astype(str)
    pb, pm = d["bicubic__PSNR"], d["model__PSNR"]
    idx = {n: i for i, n in enumerate(nama)}

    files = sorted(os.listdir(HR_DIR))
    rng = np.random.default_rng(0)
    pick = [files[i] for i in rng.choice(len(files), min(N_SAMPEL, len(files)), replace=False)]

    std, pb_s, pm_s = [], [], []
    for f in pick:
        stem = f[:-4]
        if stem not in idx:
            continue
        a = np.load(os.path.join(HR_DIR, f)).astype("float32")
        v = a[np.isfinite(a)]
        if v.size < 100:
            continue
        std.append(float(v.std()))
        pb_s.append(float(pb[idx[stem]]))
        pm_s.append(float(pm[idx[stem]]))

    std = np.asarray(std)
    pb_s = np.asarray(pb_s)
    pm_s = np.asarray(pm_s)
    gain = pm_s - pb_s
    ok = np.isfinite(pb_s) & np.isfinite(pm_s)
    std, pb_s, pm_s, gain = std[ok], pb_s[ok], pm_s[ok], gain[ok]

    rho_psnr = spearmanr(std, pb_s)
    rho_gain = spearmanr(std, gain)

    q = np.quantile(std, [0.2, 0.4, 0.6, 0.8])
    batas = [(-np.inf, q[0], "20% paling halus"), (q[0], q[1], "20–40%"),
             (q[1], q[2], "40–60%"), (q[2], q[3], "60–80%"),
             (q[3], np.inf, "20% paling bertekstur")]
    kelompok = []
    for lo, hi, label in batas:
        m = (std >= lo) & (std < hi)
        kelompok.append({
            "label": label,
            "n": int(m.sum()),
            "psnr_bicubic": round(float(pb_s[m].mean()), 3),
            "psnr_model": round(float(pm_s[m].mean()), 3),
            "gain": round(float(gain[m].mean()), 3),
        })

    simulasi = []
    for drop in (0.10, 0.20):
        cut = np.quantile(std, drop)
        keep = std > cut
        simulasi.append({
            "buang_fraksi": drop,
            "n_sisa": int(keep.sum()),
            "psnr_bicubic": round(float(pb_s[keep].mean()), 3),
            "psnr_model": round(float(pm_s[keep].mean()), 3),
            "gain": round(float(gain[keep].mean()), 3),
        })

    hasil = {
        "n_patch": int(std.size),
        "sumber_per_patch": NPZ,
        "korelasi_std_vs_psnr_bicubic": {
            "rho": round(float(rho_psnr.statistic), 4),
            "p": float(rho_psnr.pvalue),
        },
        "korelasi_std_vs_gain": {
            "rho": round(float(rho_gain.statistic), 4),
            "p": float(rho_gain.pvalue),
        },
        "kelompok": kelompok,
        "simulasi_buang_patch_halus": simulasi,
        "semua_patch": {
            "psnr_bicubic": round(float(pb_s.mean()), 3),
            "psnr_model": round(float(pm_s.mean()), 3),
            "gain": round(float(gain.mean()), 3),
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)
    print("tersimpan:", OUT)
    print(f"  n={hasil['n_patch']} · rho(tekstur,PSNR)={hasil['korelasi_std_vs_psnr_bicubic']['rho']}"
          f" · rho(tekstur,gain)={hasil['korelasi_std_vs_gain']['rho']}")
    for k in kelompok:
        print(f"  {k['label']:22} n={k['n']:4d} bicubic={k['psnr_bicubic']:6.2f} "
              f"model={k['psnr_model']:6.2f} gain={k['gain']:+.2f}")


if __name__ == "__main__":
    main()