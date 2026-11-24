"""G6 — Grafik uji berpasangan antar-model (menguatkan Bab IV).

Membaca hasil uji berpasangan val penuh (Wilcoxon, win-rate, CI 95%) dan
opsional data PSNR per patch (.npz) untuk menunjukkan bahwa selisih kecil
antar-model itu **sistematis**, bukan derau.

Usage:
    python backend/scripts/make_paired_figure.py
    python backend/scripts/make_paired_figure.py --json results/metrics/paired_comparison_val_full.json
    python backend/scripts/make_paired_figure.py --npz results/metrics/paired_comparison_val_full_dump_per_patch.npz
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import numpy as np


def _id(x: float, dec: int = 2) -> str:
    """Angka gaya Indonesia: koma desimal."""
    return f"{x:.{dec}f}".replace(".", ",")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/metrics/paired_comparison_val_full.json")
    ap.add_argument("--npz", default=None,
                    help="Data per-patch (.npz). Default: cari otomatis di sebelah --json")
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    if not os.path.exists(args.json):
        raise SystemExit(f"tidak ada {args.json} — jalankan paired_comparison.py dulu")
    data = json.load(open(args.json, encoding="utf-8"))
    meta = data["_meta"]
    n = meta["n_patches"]

    if args.npz is None:
        base = os.path.splitext(args.json)[0]
        for cand in (base + "_per_patch.npz",
                     "results/metrics/paired_comparison_val_full_dump_per_patch.npz",
                     base.replace("_dump", "") + "_per_patch.npz"):
            if os.path.exists(cand):
                args.npz = cand
                break
    per = None
    if args.npz and os.path.exists(args.npz):
        per = np.load(args.npz)
        print(f"Per-patch: {args.npz} ({', '.join(per.files[:6])} …)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comp = {c["pair"]: c for c in data["comparisons"]}

    def get(a, b):
        return comp.get(f"{a} vs {b}")

    ours, bic = "main", "bicubic"
    vs_bic = [(lbl, get(m, bic)) for lbl, m in
              (("Bilinear", "bilinear"), ("ESPCN", "espcn"),
               ("EDSR", "edsr"), ("Ours (ResidualThermalSR)", "main"))]
    vs_bic = [(lbl, c) for lbl, c in vs_bic if c]

    # warna: model kita disorot
    HIGHLIGHT = "#1a56db"
    MUTED = "#94a3b8"

    fig = plt.figure(figsize=(13.5, 9.2), dpi=args.dpi)
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.42)

    # ---------- Panel A: Δ PSNR vs bicubic + CI 95% ----------
    axA = fig.add_subplot(gs[0, 0])
    labels = [lbl for lbl, _ in vs_bic]
    means = [c["mean_diff_db"] for _, c in vs_bic]
    lo = [c["mean_diff_db"] - c["ci95_diff_db"][0] for _, c in vs_bic]
    hi = [c["ci95_diff_db"][1] - c["mean_diff_db"] for _, c in vs_bic]
    colors = [HIGHLIGHT if "Ours" in l else MUTED for l in labels]
    y = np.arange(len(labels))
    axA.barh(y, means, xerr=[lo, hi], color=colors, edgecolor="#1e293b",
             error_kw=dict(ecolor="#334155", lw=1.0, capsize=3))
    for yi, (m, (lbl, c)) in zip(y, zip(means, vs_bic)):
        # Bilinear bisa NEGATIF terhadap bicubic. Dulu sumbu dimulai dari 0,
        # sehingga bar negatif hilang dan labelnya keluar bidang.
        teks = (f"{'+' if m >= 0 else '−'}{_id(abs(m))} dB · menang "
                f"{_id(c['win_rate_a_over_b']*100)}%")
        if m >= 0:
            axA.text(m + 0.10, yi, teks, va="center", fontsize=8.0)
        else:
            axA.text(m - 0.10, yi, teks, va="center", ha="right", fontsize=8.0)
    axA.set_yticks(y); axA.set_yticklabels(labels, fontsize=8.5)
    axA.set_xlabel("Selisih PSNR terhadap bicubic (dB), rata-rata ± CI 95% berpasangan", fontsize=8.5)
    axA.set_title("(a) Semua model DL vs baseline bicubic", fontsize=9.5, fontweight="bold")
    # Ruang di kiri/kanan dicadangkan untuk label; sebelumnya teks terpotong
    # di tepi sumbu (label Bilinear dan Ours hilang sebagian).
    _kiri = min(0.0, min(means) - 1.9)
    axA.set_xlim(_kiri, max(means) + 2.3)
    axA.axvline(0, color="#334155", linewidth=0.8)
    axA.grid(axis="x", alpha=0.25, linestyle=":")
    axA.text(0.02, 0.03, f"n = {n:,} patch (split val) · semua metode diuji pada patch yang sama",
             transform=axA.transAxes, fontsize=7.5, color="#475569")

    # ---------- Panel B: win-rate vs bicubic ----------
    axB = fig.add_subplot(gs[0, 1])
    wr = [c["win_rate_a_over_b"] * 100 for _, c in vs_bic]
    axB.barh(y, wr, color=colors, edgecolor="#1e293b")
    for yi, (w, (lbl, c)) in zip(y, zip(wr, vs_bic)):
        p = c["wilcoxon"].get("p_value")
        ptxt = "p < 1e-300" if (p is not None and p < 1e-300) else (
            f"p = {p:.1e}" if p is not None else "p = n/a")
        axB.text(min(w + 0.8, 101), yi,
                 f"{_id(w)}% · {ptxt} · r_rb {_id(c['wilcoxon'].get('rank_biserial', 0))}",
                 va="center", fontsize=8.0)
    axB.set_yticks(y); axB.set_yticklabels(labels, fontsize=8.5)
    axB.set_xlim(0, 142)
    axB.set_xlabel("Persentase patch yang dimenangkan model (%) · Wilcoxon signed-rank", fontsize=8.5)
    axB.set_title("(b) Seberapa konsisten menang per patch", fontsize=9.5, fontweight="bold")
    axB.axvline(50, color="#b91c1c", linestyle="--", linewidth=0.9)
    axB.text(50.6, -0.55, "50% = imbang", fontsize=7.2, color="#b91c1c")
    axB.grid(axis="x", alpha=0.25, linestyle=":")

    # ---------- Panel C: Δ PSNR Ours vs tiap model ----------
    axC = fig.add_subplot(gs[1, 0])
    rivals = [(lbl, get(ours, m)) for lbl, m in
              (("Bilinear", "bilinear"), ("ESPCN", "espcn"), ("EDSR", "edsr"))]
    rivals = [(lbl, c) for lbl, c in rivals if c]
    if get(ours, bic):
        rivals.append(("Bicubic", get(ours, bic)))
    rl = [l for l, _ in rivals]
    rm = [c["mean_diff_db"] for _, c in rivals]
    rlo = [c["mean_diff_db"] - c["ci95_diff_db"][0] for _, c in rivals]
    rhi = [c["ci95_diff_db"][1] - c["mean_diff_db"] for _, c in rivals]
    yc = np.arange(len(rl))
    axC.barh(yc, rm, xerr=[rlo, rhi], color=[HIGHLIGHT if l != "EDSR" else "#f59e0b" for l in rl],
             edgecolor="#1e293b", error_kw=dict(ecolor="#334155", lw=1.0, capsize=3))
    for yi, (m, (lbl, c)) in zip(yc, zip(rm, rivals)):
        axC.text(m + 0.06, yi,
                 f"+{_id(m, 3)} dB · menang {_id(c['win_rate_a_over_b']*100)}%",
                 va="center", fontsize=8.0)
    axC.set_yticks(yc); axC.set_yticklabels([f"Ours vs {l}" for l in rl], fontsize=8.5)
    axC.set_xlabel("Selisih PSNR rata-rata (dB) — Ours dikurangi pembanding", fontsize=8.5)
    axC.set_title("(c) Ours vs setiap pembanding (paling dekat: EDSR)", fontsize=9.5, fontweight="bold")
    axC.set_xlim(0, max(rm) * 1.55)
    axC.grid(axis="x", alpha=0.25, linestyle=":")

    # ---------- Panel D: distribusi Δ per patch (Ours − EDSR) ----------
    axD = fig.add_subplot(gs[1, 1])
    if per is not None and "psnr_main" in per.files and "psnr_edsr" in per.files:
        d = per["psnr_main"] - per["psnr_edsr"]
        axD.hist(d, bins=80, color=HIGHLIGHT, alpha=0.85, edgecolor="white", linewidth=0.3)
        axD.axvline(0, color="#b91c1c", linestyle="--", linewidth=1.2)
        axD.axvline(np.median(d), color="#15803d", linestyle="-", linewidth=1.4)
        axD.set_yscale("log")
        axD.set_xlabel("Selisih PSNR per patch: Ours − EDSR (dB)", fontsize=8.5)
        axD.set_ylabel("Jumlah patch (skala log)", fontsize=8.5)
        axD.set_title("(d) Distribusi selisih per patch — bukan derau", fontsize=9.5,
                      fontweight="bold")
        pos = float((d > 0).mean()) * 100
        txt = (f"median Δ = {'+' if np.median(d) >= 0 else '−'}{_id(abs(float(np.median(d))), 3)} dB\n"
               f"rata-rata Δ = {'+' if d.mean() >= 0 else '−'}{_id(abs(float(d.mean())), 3)} dB\n"
               f"menang di {_id(pos)}% patch\n"
               f"garis hijau = median, merah = 0 (imbang)")
        axD.text(0.02, 0.97, txt, transform=axD.transAxes, va="top", fontsize=8,
                 bbox=dict(boxstyle="round,pad=0.4", fc="#f1f5f9", ec="#94a3b8"))
        axD.grid(alpha=0.2, linestyle=":")
    else:
        axD.axis("off")
        axD.text(0.5, 0.5, "Panel distribusi butuh data per-patch.\nJalankan:\n"
                           "paired_comparison.py --dump-per-patch",
                 ha="center", va="center", fontsize=9, color="#b91c1c")

    fig.suptitle("Uji berpasangan antar-model pada citra termal Landsat ST_B10 (SR 4×, split val, "
                 f"{n:,} patch)",
                 fontsize=12.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.935,
             "Protokol identik evaluate_final.py (data ternormalisasi [0,1], data_range = 1.0); "
             "setiap metode dinilai pada patch yang sama sehingga selisih dapat diuji berpasangan",
             ha="center", fontsize=8.5, color="#334155")

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = os.path.join(args.outdir, f"uji_berpasangan_val_{stamp}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    trace = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_json": args.json, "source_npz": args.npz,
        "n_patches": n,
        "mean_psnr": data["means"],
        "comparisons": data["comparisons"],
        "figure": png,
    }
    jp = os.path.join(args.outdir, f"uji_berpasangan_val_{stamp}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)

    print(f"\nGambar: {png}")
    print(f"Jejak : {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())