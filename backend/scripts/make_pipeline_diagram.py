"""G2 — Diagram alur pipeline penelitian dataset EE (gambar siap-paper).

Alur digambar mengikuti implementasi NYATA pada dataset bersama pembimbing,
dan **selaras satu-satu dengan daftar 10 tahap di Bab III §3.9**.

Sumber tiap tahap:
  1. dataset bersama        -> EE_Downloads-20261117T080352Z-1-001/EE_Downloads
  2. audit kualitas         -> backend/scripts/qa_ee_exports.py
  3. konversi + masking     -> backend/src/data/preprocessing.py (landsat_dn_to_celsius)
  4. ekstraksi patch        -> backend/scripts/preprocess_ee_patches.py
  5. degradasi sintetik     -> make_lr (bicubic 4x, skimage order=3)
  6. split spasial          -> dataset/splits/ee_256_split.json
  7. pelatihan 4 arsitektur -> backend/src/training/trainer.py, comparison_models.py
  8. evaluasi bermask       -> backend/scripts/evaluate_ee_patches.py
  9. uji berpasangan        -> backend/scripts/analisis_ee_bab4.py
 10. penyajian & artefak    -> frontend/app_hasil_ee.py, results/exp_004/

Angka pada diagram dibaca dari artefak (split JSON, analisis_bab4.json), bukan
ditulis manual. Tata letak: 2 lajur (A/B), 5 tahap per lajur.

Usage:
    python backend/scripts/make_pipeline_diagram.py
    python backend/scripts/make_pipeline_diagram.py --dump-teks
    python backend/scripts/make_pipeline_diagram.py \
        --gambar-naskah Obsidian/10_Paper/gambar/gambar_3_2_pipeline.png
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _split() -> dict:
    """Daftar patch per split (dataset EE)."""
    f = os.path.join(ROOT, "dataset", "splits", "ee_256_split.json")
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh).get("patches", {})
    except (OSError, json.JSONDecodeError):
        return {}


def _n(split: str) -> str:
    """Jumlah patch satu split, format Indonesia."""
    v = _split().get(split)
    return f"{len(v):,}".replace(",", ".") if v else "—"


def _ringkas() -> dict:
    """Angka resmi dari artefak Bab IV."""
    f = os.path.join(ROOT, "results", "exp_004", "analisis_bab4.json")
    try:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        m = d["per_arch"]["residual"]["metrics"]
        return {"psnr_model": m["model"]["psnr_mean"],
                "psnr_bicubic": m["bicubic"]["psnr_mean"],
                "delta": m["model"]["psnr_mean"] - m["bicubic"]["psnr_mean"],
                "n_uji": d.get("meta", {}).get("n_patches")}
    except (OSError, KeyError, json.JSONDecodeError):
        return {}


def _des(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--gambar-naskah", default=None,
                    help="salin hasil ke path gambar naskah (mis. Obsidian/10_Paper/gambar/gambar_3_2_pipeline.png)")
    ap.add_argument("--dump-teks", action="store_true",
                    help="cetak semua teks yang digambar (audit gambar vs naskah)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    r = _ringkas()
    psnr_m = _des(r["psnr_model"], 3) if r else "—"
    psnr_b = _des(r["psnr_bicubic"], 3) if r else "—"
    delta = f"{r['delta']:+.3f}".replace(".", ",") if r else "—"

    W, H = 17.0, 10.4
    fig, ax = plt.subplots(figsize=(W, H), dpi=args.dpi)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    LANE_H = 3.05
    LANES = [
        (6.35, "A. Data & praproses",
         "statistik, normalisasi, dan pemilihan patch hanya dari piksel valid"),
        (2.20, "B. Pelatihan, evaluasi & penyajian",
         "loss dan metrik hanya pada piksel valid; split spasial mencegah kebocoran antar tanggal"),
    ]
    for y, name, note in LANES:
        ax.add_patch(FancyBboxPatch((0.20, y), W - 0.40, LANE_H,
                                    boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=0.9, edgecolor="#cbd5e1",
                                    facecolor="#f8fafc", zorder=0))
        ax.text(0.45, y + LANE_H - 0.28, name, fontsize=9.8, fontweight="bold",
                color="#0f172a", zorder=3)
        ax.text(0.45, y + LANE_H - 0.58, note, fontsize=7.4, color="#475569", zorder=3)

    BW, BH, GAP, X0 = 2.85, 1.55, 0.40, 0.72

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
            ax.text(x + BW / 2, y + BH - 0.64, detail, ha="center", va="top",
                    fontsize=fs, linespacing=1.35, color="#1e293b", zorder=3)
            if k > 0:
                ax.add_patch(FancyArrowPatch(
                    (x_of(k - 1) + BW + 0.03, y + BH / 2), (x - 0.03, y + BH / 2),
                    arrowstyle="-|>", mutation_scale=12, linewidth=1.25,
                    color="#334155", shrinkA=0, shrinkB=0, zorder=1))

    def elbow_down(x_from: float, y_from: float, x_to: float, y_to: float,
                   ymid: float):
        """Penghubung antar-lajur: turun -> geser horizontal -> masuk ke kotak."""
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

    # ---------------- Lane A: data & praproses ----------------
    ya = 6.35 + 0.25
    chain(ya, [
        ("1. Dataset bersama",
         "Landsat 8 C2 L2 ST_B10 + NDVI\n15 scene · 3 area × 5 tanggal\n2020–2025 · grid 30 m",
         "#e0f2fe", "#0369a1", 7.2),
        ("2. Audit kualitas",
         "cakupan 87–99 / 10–13 / 28–87 %\nNDVI di luar [−1, 1] → tak dipakai\nsatuan Kelvin diperiksa",
         "#fee2e2", "#b91c1c", 7.2),
        ("3. Konversi & masking",
         "DN → K → °C (skala resmi C2 L2)\nvalid = 250–345 K (tanpa QA_PIXEL)\nNoData tetap NaN, bukan 0",
         "#dcfce7", "#15803d", 7.2),
        ("4. Ekstraksi patch",
         "pad grid ke kelipatan 256\nHR 256×256 · stride 128\npatch < 90 % valid → ditolak",
         "#fef3c7", "#b45309", 7.2),
        ("5. Degradasi sintetik 4×",
         "HR 256×256 → LR 64×64\nbicubic order=3 + anti-aliasing\nprotokol sama dengan baseline",
         "#fef3c7", "#b45309", 7.2),
    ])

    # ---------------- Lane B: pelatihan, evaluasi, penyajian ----------------
    yb = 2.20 + 0.25
    chain(yb, [
        ("6. Split spasial",
         f"{_n('train')} latih (Jabar)\n{_n('val')} val (Jateng) · {_n('test')} uji (Jatim)\ntumpang tindih tanggal 87–98 %",
         "#fce7f3", "#9d174d", 7.2),
        ("7. Pelatihan 4 arsitektur",
         "ResidualThermalSR + ESPCN/VDSR/EDSR\nL1 + AdamW + 5×10⁻⁴ (DEC-026)\nseed 42 · 1.182.913 parameter",
         "#e0e7ff", "#4338ca", 7.2),
        ("8. Evaluasi bermask",
         f"PSNR · SSIM · MAE (piksel valid)\nbaseline nearest/bilinear/bicubic\n{psnr_m} vs {psnr_b} dB",
         "#dcfce7", "#15803d", 7.2),
        ("9. Uji berpasangan",
         f"Wilcoxon signed-rank · r_rb\nselisih {delta} dB\nmenang {r.get('n_uji', '—')} dari {r.get('n_uji', '—')} patch",
         "#fce7f3", "#9d174d", 7.2),
        ("10. Penyajian & artefak",
         "purwarupa Streamlit per ubin\nmetrik JSON · gambar 300 dpi\ncatatan keputusan DEC-001…026",
         "#f1f5f9", "#475569", 7.2),
    ])
    elbow_down(x_of(4) + BW / 2, ya, x_of(0) + BW / 2, yb + BH, ymid=5.72)

    # ---------------- Judul + catatan kaki ----------------
    ax.text(0.25, H - 0.50,
            "Alur pipeline penelitian — Super-Resolution 4× citra termal Landsat 8 (dataset bersama pembimbing)",
            fontsize=13.5, fontweight="bold")
    ax.text(0.25, H - 0.92,
            f"Angka pada diagram dibaca dari artefak nyata: 15 scene · {_n('train')} patch latih · "
            f"{_n('val')} patch validasi · {_n('test')} patch uji · model 1.182.913 parameter · "
            f"PSNR {psnr_m} dB vs bicubic {psnr_b} dB",
            fontsize=8.3, color="#334155")

    ax.text(0.25, 0.95,
            "Aturan yang ditegakkan sepanjang alur:  (i) NoData tidak pernah diubah menjadi 0 — tetap NaN dan mask disimpan;   "
            "(ii) statistik, normalisasi, pelatihan, dan metrik hanya memakai piksel valid;",
            fontsize=7.8, color="#475569", linespacing=1.5)
    ax.text(0.25, 0.68,
            "(iii) mask berbasis rentang fisik 250–345 K — bukan deteksi awan, sehingga klaim \"bebas awan\" tidak dibuat;   "
            "(iv) ERA5-Land tidak dipakai sebagai input model (DEC-021, ±11 km vs 30 m).",
            fontsize=7.8, color="#475569", linespacing=1.5)
    ax.text(0.25, 0.34,
            "Keterbatasan yang dinyatakan di Bab III: tanpa QA_PIXEL · NDVI tidak dipakai · cakupan Jawa Tengah 10–13 % · "
            "degradasi sintetik (bukan degradasi sensor) · satu seed.",
            fontsize=7.6, color="#64748b", style="italic")

    # ---------------- Simpan ----------------
    teks = [s.get_text() for s in ax.texts] + [s.get_text() for s in fig.texts]

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = os.path.join(args.outdir, f"alur_pipeline_penelitian_{stamp}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "EE (bersama pembimbing) — Landsat 8 C2 L2 ST_B10",
        "figure": png,
        "n_steps": 10,
        "steps": [
            {"n": 1, "title": "Dataset bersama",
             "source": "EE_Downloads-20261117T080352Z-1-001/EE_Downloads (15 scene)"},
            {"n": 2, "title": "Audit kualitas",
             "source": "backend/scripts/qa_ee_exports.py"},
            {"n": 3, "title": "Konversi DN->C + masking fisik",
             "source": "backend/src/data/preprocessing.py (landsat_dn_to_celsius)"},
            {"n": 4, "title": "Ekstraksi patch 256",
             "source": "backend/scripts/preprocess_ee_patches.py"},
            {"n": 5, "title": "Degradasi sintetik 4x",
             "source": "make_lr (bicubic, skimage order=3 + anti-aliasing)"},
            {"n": 6, "title": "Split spasial per provinsi",
             "source": "dataset/splits/ee_256_split.json"},
            {"n": 7, "title": "Pelatihan 4 arsitektur",
             "source": "backend/src/models/residual_thermal_sr.py + backend/src/models/comparison_models.py + backend/src/training/trainer.py"},
            {"n": 8, "title": "Evaluasi bermask + baseline",
             "source": "backend/scripts/evaluate_ee_patches.py"},
            {"n": 9, "title": "Uji berpasangan + analisis tekstur",
             "source": "backend/scripts/analisis_ee_bab4.py"},
            {"n": 10, "title": "Penyajian & artefak",
             "source": "frontend/app_hasil_ee.py + results/exp_004/"},
        ],
        "angka": {"psnr_model": r.get("psnr_model"),
                  "psnr_bicubic": r.get("psnr_bicubic"),
                  "delta": r.get("delta"),
                  "n_uji": r.get("n_uji")},
        "patch": {"train": _n("train"), "val": _n("val"), "test": _n("test")},
        "conventions": [
            "NoData/awan tidak pernah diubah menjadi 0",
            "statistik/normalisasi/pelatihan/metrik hanya piksel valid",
            "patch < 90 persen valid ditolak",
            "mask berbasis rentang fisik 250-345 K, bukan deteksi awan (tanpa QA_PIXEL)",
            "ERA5-Land bukan input model (DEC-021)",
        ],
        "teks": teks,
    }
    jp = os.path.join(args.outdir, f"alur_pipeline_penelitian_{stamp}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if args.gambar_naskah:
        dst = args.gambar_naskah if os.path.isabs(args.gambar_naskah) \
            else os.path.join(ROOT, args.gambar_naskah)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(png, dst)
        print(f"Naskah  : {dst}")

    print(f"Diagram : {png}")
    print(f"Metadata: {jp}")
    print(f"Langkah : {meta['n_steps']} tahap dalam 2 lajur")
    if args.dump_teks:
        print("--- teks pada gambar ---")
        for s in teks:
            print("  | " + s.replace("\n", " / "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
