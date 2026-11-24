"""G2 — Diagram alur pipeline penelitian (gambar siap-paper).

Alur digambar mengikuti implementasi NYATA:
  cloud masking    -> backend/src/data/cloud_masking.py
  °C & normalisasi -> backend/src/data/preprocessing.py
  tiling + rejeksi -> backend/scripts/preprocess_java_patches.py
  LR sintetik & latihan -> backend/src/training/trainer.py
  metrik valid-only & uji berpasangan -> backend/src/evaluation/evaluator.py,
      backend/scripts/paired_comparison.py
  inferensi & mosaik -> backend/scripts/inference_full_java.py,
      backend/scripts/render_java_v5.py
  GUI -> frontend/app.py

Tata letak: 3 lajur (A/B/C), 5 tahap per lajur, 15 tahap total, dengan
penghubung "elbow" antar-lajur supaya urutan 1 → … → 15 terbaca jelas.

Usage:
    python backend/scripts/make_pipeline_diagram.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _jml_patch(split: str) -> str:
    """Jumlah patch dibaca dari folder dataset (bukan angka hardcode)."""
    d = os.path.join(ROOT, "dataset", "processed", "patches_qa", split, "hr")
    try:
        n = len([f for f in os.listdir(d) if f.endswith(".npy")])
        return f"{n:,}".replace(",", ".")
    except FileNotFoundError:
        return "—"


def _mosaik() -> dict:
    f = os.path.join(ROOT, "results", "full_java", "mosaik_v11_stats.json")
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    W, H = 17.0, 10.8
    fig, ax = plt.subplots(figsize=(W, H), dpi=args.dpi)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    LANE_H = 2.34
    LANES = [
        (7.10, "A. Data & praproses",
         "statistik, normalisasi, dan pemilihan patch hanya dari piksel valid"),
        (4.20, "B. Pelatihan & evaluasi",
         "loss dan metrik hanya pada piksel valid (mask QA_PIXEL dibawa sampai evaluasi)"),
        (1.30, "C. Inferensi & penyajian",
         "inferensi mosaik seluruh Pulau Jawa, lalu disajikan lewat GUI"),
    ]
    for y, name, note in LANES:
        ax.add_patch(FancyBboxPatch((0.20, y), W - 0.40, LANE_H,
                                    boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=0.9, edgecolor="#cbd5e1",
                                    facecolor="#f8fafc", zorder=0))
        ax.text(0.45, y + LANE_H - 0.28, name, fontsize=9.8, fontweight="bold",
                color="#0f172a", zorder=3)
        ax.text(0.45, y + LANE_H - 0.58, note, fontsize=7.4, color="#475569", zorder=3)

    BW, BH, GAP, X0 = 2.85, 1.20, 0.40, 0.72

    def x_of(k: int) -> float:
        return X0 + k * (BW + GAP)

    def chain(y: float, items):
        """Gambar kotak berurutan + panah antar kotak yang berdampingan."""
        for k, (title, detail, fc, ec, fs) in enumerate(items):
            x = x_of(k)
            ax.add_patch(FancyBboxPatch((x, y), BW, BH,
                                        boxstyle="round,pad=0.05,rounding_size=0.10",
                                        linewidth=1.15, edgecolor=ec, facecolor=fc,
                                        zorder=2))
            ax.text(x + BW / 2, y + BH - 0.24, title, ha="center", va="top",
                    fontsize=8.9, fontweight="bold", zorder=3)
            ax.text(x + BW / 2, y + BH - 0.62, detail, ha="center", va="top",
                    fontsize=fs, linespacing=1.35, color="#1e293b", zorder=3)
            if k > 0:
                ax.add_patch(FancyArrowPatch(
                    (x_of(k - 1) + BW + 0.03, y + BH / 2), (x - 0.03, y + BH / 2),
                    arrowstyle="-|>", mutation_scale=12, linewidth=1.25,
                    color="#334155", shrinkA=0, shrinkB=0, zorder=1))

    def elbow_down(x_from: float, y_from: float, x_to: float, y_to: float,
                   ymid: float | None = None):
        """Penghubung antar-lajur: turun → geser horizontal → masuk ke kotak.

        `ymid` harus diisi dengan **pusat celah antar-lajur** supaya garis
        horizontal tidak memotong judul/teks lajur maupun kotak anotasi.
        """
        if ymid is None:
            ymid = (y_from + y_to) / 2
        ax.plot([x_from, x_from], [y_from, ymid], color="#1a56db", linewidth=1.35,
                zorder=1, solid_capstyle="round")
        ax.plot([x_from, x_to], [ymid, ymid], color="#1a56db", linewidth=1.35,
                zorder=1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch((x_to, ymid), (x_to, y_to - 0.03),
                                     arrowstyle="-|>", mutation_scale=12,
                                     linewidth=1.35, color="#1a56db",
                                     shrinkA=0, shrinkB=0, zorder=1))
        ax.text(x_to + 0.16, ymid + 0.03, "lanjut", fontsize=7.4, color="#1a56db",
                ha="left", va="bottom", zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.95))

    # ---------------- Lane A ----------------
    ya = 7.35
    chain(ya, [
        ("1. Masukan Landsat C2 L2",
         "ST_B10 (DN) + QA_PIXEL\n(+ QA_RADSAT bila tersedia)", "#e0f2fe", "#0369a1", 7.4),
        ("2. Cloud masking",
         "fill · dilated cloud · cirrus\ncloud · cloud shadow → NaN\n(bitmask 31; tidak diisi)",
         "#fee2e2", "#b91c1c", 7.2),
        ("3. Konversi ke °C",
         "skala resmi Landsat C2 L2\n(DN → Kelvin → °C)", "#dcfce7", "#15803d", 7.4),
        ("4. Normalisasi & clip",
         "statistik hanya piksel valid\nNoData tetap NaN (bukan 0)", "#dcfce7", "#15803d", 7.4),
        ("5. Tiling patch",
         "HR 96×96 ↔ LR 24×24\npatch < 80 % valid → ditolak\nmask per patch disimpan (.npy)",
         "#fef3c7", "#b45309", 7.2),
    ])

    # ---------------- Lane B ----------------
    yb = 4.45
    chain(yb, [
        ("6. Degradasi sintetik 4×",
         "LR dibuat dari HR via\nbicubic downsample 4×", "#fef3c7", "#b45309", 7.4),
        ("7. ResidualThermalSR",
         "8 residual block + PixelShuffle\n1.182.913 parameter\nbasis bicubic + koreksi 0,06·tanh",
         "#e0e7ff", "#4338ca", 7.2),
        ("8. Loss komposit bermask",
         "0,6·MAE + 0,2·MSE + 0,2·gradien\nhanya piksel valid", "#e0e7ff", "#4338ca", 7.4),
        ("9. Evaluasi val penuh",
         f"{_jml_patch('val')} patch · PSNR/SSIM/MAE\nhanya piksel valid", "#dcfce7", "#15803d", 7.4),
        ("10. Uji berpasangan",
         "Wilcoxon + win-rate + effect size\nsemua model di patch yang sama",
         "#fce7f3", "#9d174d", 7.3),
    ])
    elbow_down(x_of(4) + BW / 2, ya, x_of(0) + BW / 2, yb + BH, ymid=6.82)

    # catatan ERA5 — diletakkan di area footer supaya TIDAK menabrak jalur
    # penghubung antar-lajur (versi sebelumnya menutupi label "lanjut")
    ax.add_patch(FancyBboxPatch((X0, 0.02), 8.6, 0.40,
                                boxstyle="round,pad=0.05,rounding_size=0.10",
                                linewidth=1.0, edgecolor="#94a3b8",
                                facecolor="#f1f5f9", linestyle="--", zorder=2))
    ax.text(X0 + 4.30, 0.22,
            "ERA5-Land (data pendamping) — tidak dipakai sebagai input model SR "
            "(DEC-006, ±9 km vs 30 m ≈ 300×)",
            fontsize=7.2, ha="center", va="center", color="#475569", zorder=3)

    # ---------------- Lane C ----------------
    yc = 1.55
    chain(yc, [
        ("11. Inferensi 20 scene",
         "inferensi per-tile\n(bukan sekali jalan)", "#e0f2fe", "#0369a1", 7.4),
        ("12. Mosaik + gap-fill",
         "agregasi 20 scene → isi rongga\nnearest-valid + buang outlier\n< 6 °C / > 65 °C",
         "#fef3c7", "#b45309", 7.2),
        ("13. Peta suhu Jawa",
         f"PNG + GeoTIFF ({_mosaik().get('lebar',0):,}×{_mosaik().get('tinggi',0):,})\n{_mosaik().get('piksel_valid',0):,} piksel valid".replace(",", "."), "#dcfce7", "#15803d", 7.4),
        ("14. GUI Streamlit",
         "QC cloud mask · praproses · SR\nmetrik · mode demo sidang", "#e0e7ff", "#4338ca", 7.3),
        ("15. Keluaran & jejak",
         "metrik JSON · gambar 300 dpi\ncatatan vault · cek reproducibility",
         "#f1f5f9", "#475569", 7.3),
    ])
    elbow_down(x_of(4) + BW / 2, yb, x_of(0) + BW / 2, yc + BH, ymid=3.92)

    ax.text(0.25, H - 0.50,
            "Alur pipeline penelitian — Super-Resolution 4× citra termal Landsat (Pulau Jawa)",
            fontsize=13.5, fontweight="bold")
    ax.text(0.25, H - 0.92,
            f"Angka pada diagram berasal dari artefak nyata: 20 scene · {_jml_patch('train')} patch latih · "
            f"{_jml_patch('val')} patch val · model 1.182.913 parameter · peta "
            f"{_mosaik().get('lebar',0):,}×{_mosaik().get('tinggi',0):,} piksel".replace(",", "."),
            fontsize=8.3, color="#334155")
    ax.text(0.25, 0.72,
            "Aturan yang ditegakkan sepanjang alur: (i) NoData/awan tidak pernah diubah menjadi 0 — tetap NaN dan mask disimpan;   "
            "(ii) statistik, normalisasi, pelatihan, dan metrik hanya memakai piksel valid;\n"
            "(iii) ERA5-Land bukan input model (DEC-006, ±9 km vs 30 m ≈ 300×);   "
            "(iv) setiap angka dapat ditelusuri ke skrip dan artefaknya.",
            fontsize=7.8, color="#475569", linespacing=1.5)

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = os.path.join(args.outdir, f"alur_pipeline_penelitian_{stamp}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "figure": png,
        "n_steps": 15,
        "steps": [
            {"n": 1, "title": "Masukan Landsat C2 L2", "source": "dataset/raw/landsat_java/*.tif"},
            {"n": 2, "title": "Cloud masking QA_PIXEL", "source": "backend/src/data/cloud_masking.py"},
            {"n": 3, "title": "Konversi ke °C", "source": "backend/src/data/preprocessing.py"},
            {"n": 4, "title": "Normalisasi & clip", "source": "configs/exp_001.yaml (temp_min/temp_max)"},
            {"n": 5, "title": "Tiling patch + rejeksi", "source": "backend/scripts/preprocess_java_patches.py"},
            {"n": 6, "title": "Degradasi sintetik 4×", "source": "make_lr (bicubic downsample)"},
            {"n": 7, "title": "ResidualThermalSR", "source": "backend/src/models/residual_thermal_sr.py"},
            {"n": 8, "title": "Loss komposit bermask", "source": "ThermalSRLoss.forward(mask=...)"},
            {"n": 9, "title": "Evaluasi val penuh", "source": "backend/scripts/evaluate_final.py"},
            {"n": 10, "title": "Uji berpasangan", "source": "backend/scripts/paired_comparison.py"},
            {"n": 11, "title": "Inferensi 20 scene", "source": "backend/scripts/inference_full_java.py"},
            {"n": 12, "title": "Mosaik + gap-fill + filter", "source": "backend/scripts/render_java_v5.py"},
            {"n": 13, "title": "Peta suhu Jawa", "source": "results/full_java/peta_java_sr_v10.png/.tif"},
            {"n": 14, "title": "GUI Streamlit", "source": "frontend/app.py"},
            {"n": 15, "title": "Keluaran & jejak", "source": "results/metrics/, results/figures/, Obsidian/"},
        ],
        "conventions": [
            "NoData/awan tidak pernah diubah menjadi 0",
            "statistik/normalisasi/pelatihan/metrik hanya piksel valid",
            "patch < 80 persen valid ditolak",
            "ERA5-Land bukan input model (DEC-006)",
        ],
    }
    jp = os.path.join(args.outdir, f"alur_pipeline_penelitian_{stamp}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Diagram : {png}")
    print(f"Metadata: {jp}")
    print("Langkah :", meta["n_steps"], "tahap dalam 3 lajur")
    return 0


if __name__ == "__main__":
    sys.exit(main())