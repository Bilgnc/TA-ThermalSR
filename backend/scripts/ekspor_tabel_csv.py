"""Ekspor tabel Bab IV ke CSV agar dapat diperiksa tanpa membaca JSON bertingkat.

Masalah yang diatasi (audit C6): Tabel 4.5 (PSNR per tanggal) hanya ada di dalam
`analisis_bab4.json`, sehingga pembimbing yang ingin memeriksa ulang harus menelusuri
JSON bertingkat. CSV dapat dibuka di Excel/LibreOffice dan di-diff.

Sumber tunggal tetap JSON; skrip ini tidak menghitung apa pun sendiri, hanya
memindahkan angka. Karena itu bila JSON berubah, CSV harus diregenerasi —
dijaga `tests/test_tabel_csv.py`.

Keluaran (di samping JSON, folder yang sama):
    tabel_4_1_biaya.csv
    tabel_4_2_perbandingan.csv
    tabel_4_3_wilcoxon.csv
    tabel_4_4_tekstur.csv
    tabel_4_5_per_tanggal.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os


def _tulis(path: str, header: list[str], baris: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(baris)
    print(f"  {os.path.basename(path):32} {len(baris):3} baris")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default="results/exp_004/analisis_bab4.json")
    ap.add_argument("--outdir", default=None, help="default: folder JSON")
    args = ap.parse_args()

    with open(args.json, encoding="utf-8") as f:
        d = json.load(f)
    outdir = args.outdir or os.path.dirname(args.json) or "."
    os.makedirs(outdir, exist_ok=True)

    meta = d["meta"]
    rentang = meta["temp_max"] - meta["temp_min"]

    def c(x):
        return round(x * rentang, 4)

    print(f"Ekspor CSV dari {args.json} ({meta['n_patches']} patch, "
          f"rentang {rentang:.0f} °C)")

    # --- Tabel 4.1: biaya komputasi -------------------------------------
    baris = []
    for arch, v in d["biaya"].items():
        label = d["per_arch"][arch]["label"] if arch in d["per_arch"] else arch
        baris.append([label, v["s_per_epoch_median"], v["s_per_epoch_min"],
                      v["s_per_epoch_max"], v["total_s"]])
    _tulis(os.path.join(outdir, "tabel_4_1_biaya.csv"),
           ["model", "s_per_epoch_median", "s_per_epoch_min", "s_per_epoch_max",
            "total_s"], baris)

    # --- Tabel 4.2: perbandingan seluruh metode -------------------------
    # Metode baseline diambil dari model utama (angkanya identik untuk semua arch).
    utama = d["per_arch"]["residual"]["metrics"]
    baris = []
    for nama, ket in (("nearest", "Nearest"), ("bilinear", "Bilinear"),
                      ("bicubic", "Bicubic")):
        m = utama[nama]
        baris.append([ket, 0, "", round(m["psnr_mean"], 3), round(m["psnr_median"], 3),
                      round(m["ssim_mean"], 4), round(m["mae_mean"], 6), c(m["mae_mean"]),
                      ""])
    for arch in ("espcn", "vdsr", "edsr", "residual"):
        v = d["per_arch"][arch]
        m = v["metrics"]["model"]
        delta = v["metrics"]["vs_bicubic"]["delta_mean"]
        baris.append([v["label"], v["params"], v["epoch"], round(m["psnr_mean"], 3),
                      round(m["psnr_median"], 3), round(m["ssim_mean"], 4),
                      round(m["mae_mean"], 6), c(m["mae_mean"]), round(delta, 3)])
    _tulis(os.path.join(outdir, "tabel_4_2_perbandingan.csv"),
           ["metode", "parameter", "epoch", "psnr_mean", "psnr_median", "ssim_mean",
            "mae_norm", "mae_celsius", "delta_vs_bicubic"], baris)

    # --- Tabel 4.3: uji berpasangan Wilcoxon ----------------------------
    baris = []
    for arch in ("residual", "edsr", "vdsr", "espcn"):
        v = d["per_arch"][arch]
        w = v["metrics"]["vs_bicubic"]
        baris.append([v["label"], round(w["delta_mean"], 3), round(w["delta_median"], 3),
                      round(w["win_frac"], 4), w["n_win"], w["n_lose"],
                      f"{w['p_value']:.3e}", round(w["rank_biserial"], 3),
                      round(w["p1"], 3), round(w["worst"], 3), round(w["best"], 3)])
    _tulis(os.path.join(outdir, "tabel_4_3_wilcoxon.csv"),
           ["model", "delta_mean", "delta_median", "win_rate", "n_win", "n_lose",
            "p_value", "rank_biserial", "persentil_1", "terburuk", "terbaik"], baris)

    # --- Tabel 4.4: tekstur ---------------------------------------------
    baris = [[b["group"], b["n"], round(b["bicubic"], 3), round(b["model"], 3),
              round(b["delta"], 3)] for b in d["tekstur"]["bins"]]
    _tulis(os.path.join(outdir, "tabel_4_4_tekstur.csv"),
           ["kelompok", "n", "bicubic", "model", "delta"], baris)

    # --- Tabel 4.5: per tanggal -----------------------------------------
    baris = []
    for tanggal, v in d["per_date"].items():
        baris.append([tanggal, v["n"], round(v["nearest"], 3), round(v["bilinear"], 3),
                      round(v["bicubic"], 3), round(v["espcn"], 3), round(v["vdsr"], 3),
                      round(v["edsr"], 3), round(v["residual"], 3),
                      round(v["delta_residual"], 3)])
    _tulis(os.path.join(outdir, "tabel_4_5_per_tanggal.csv"),
           ["tanggal", "n_patch", "nearest", "bilinear", "bicubic", "espcn", "vdsr",
            "edsr", "ResidualThermalSR", "delta_vs_bicubic"], baris)

    print(f"\nSelesai: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
