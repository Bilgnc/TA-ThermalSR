"""Sinkronkan berkas publikasi dari proyek kerja ke repository ini.

Pakai bila ada perubahan kode/dokumen di proyek kerja yang perlu ikut
dipublikasikan:

    python tools/sync_dari_proyek.py --source "G:/TA/Anthel"
    git add -A && git commit -m "..." && git push

Hanya berkas yang relevan untuk verifikasi yang disalin; dataset, checkpoint,
dan berkas > 3 MB tidak pernah ikut.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAX_BYTES = 3_000_000

EXCLUDE_PREFIXES = (
    "Obsidian", ".obsidian", ".venv", "graphify-out", "outputs/",
    "dataset/raw", "dataset/processed", "dataset/metadata", "demo_bundle",
    "EE_Downloads", "TA_Meet", "paper/", "__pycache__", "legacy",
    # tidak dipublikasikan: naskah TA, notebook, paket demo laptop
    "docs/paper/", "notebooks/", "scripts/demo_package/",
)

EXCLUDE_FILES = {
    "youtube_transcript.txt", "Untitled.canvas", "Untitled.base",
    "Untitled 1.canvas", "2026-10-07.md", "Welcome to Engram.md",
    "AGENTS.md", ".graphifyignore", "PANDUAN UTAMA PENGEMBANGAN TA.md",
    "HERMES_PROMPT_Prototype_v0.1_Thermal_Super_Resolution.md",
    # berkas milik repo publikasi ini sendiri, jangan ditimpa versi proyek kerja
    "README.md", ".gitignore", ".gitattributes",
    # split dataset lama (58.872 patch, protokol Landsat 9) — bukan split EE
    "dataset/splits/spatial_holdout.json",
}

# Dokumen internal yang tidak ikut dipublikasikan
EXCLUDE_DOCS = {
    "docs/_ANGKA_RESMI_20261029.md",
    "docs/_ARSIP_ANGKA_RESMI_20261029.md",
    "docs/_ARSIP_ANGKA_RESMI_dataset_lama_20261031.md",
    "docs/incident_unknown_edits_20261028.md",
    "docs/prompt_tampilan_gui.md",
    "docs/server_handoff.md",
    "docs/server_handoff_linux.md",
    "docs/hemat_daya_training.md",
    "docs/demo_sidang_laptop_8gb.md",
    "docs/gee_iam_fix.md",
    "docs/research_readiness_report.md",
    # laporan/audit internal — bukan bagian program
    "docs/audit_keseluruhan_20261125.md",
    "docs/supervisor_brief_qa_reexport.md",
    "docs/dataset_rebuild_bicubic.md",
}
EXCLUDE_DOC_DIRS = ("docs/CODEX/", "docs/gui_antislop/")

EXTRA = [
    "backend/scripts/analisis_ee_bab4.py",
    "backend/scripts/evaluate_ee_patches.py",
    "backend/scripts/preprocess_ee_patches.py",
    "backend/scripts/qa_ee_exports.py",
    "backend/scripts/export_ee_v2.py",
    "backend/scripts/download_ee_v2.py",
    "backend/scripts/gambar_bab4_ee.py",
    "backend/scripts/make_arch_figure.py",
    "backend/scripts/make_baseline_figure.py",
    "backend/scripts/make_sample_figure.py",
    "backend/scripts/per_patch_metrics.py",
    "backend/scripts/train_comparison_models.py",
    "backend/scripts/train_exp_001.py",
    "backend/src/models/comparison_models.py",
    "backend/src/training/trainer.py",
    "frontend/app_hasil_ee.py",
    "frontend/app.py",
    "frontend/theme.css",
    "start_hasil.bat",
    "configs/exp_002.yaml",
    "configs/exp_003.yaml",
    "configs/exp_004.yaml",
    "configs/cmp_ee4c_edsr.yaml",
    "configs/cmp_ee4c_espcn.yaml",
    "configs/cmp_ee4c_vdsr.yaml",
    "docs/analisa_dataset_EE_20261117.md",
    "docs/analisa_ekspor_v2_20261120.md",
    "docs/hasil_exp_002_exp_003_20261117.md",
    "docs/hasil_exp_004_20261118.md",
    "docs/hasil_multi_seed_20261126.md",
    "backend/scripts/analisis_multi_seed.py",
    "backend/scripts/ekspor_tabel_csv.py",
    "docs/perbandingan_arsitektur_EE_20261118.md",
    "docs/decision_log.md",
    "docs/audit_keseluruhan_20261125.md",
    # arsip angka dataset lama — dirujuk oleh docs/ANGKA_RESMI.md
    "docs/_ARSIP_ANGKA_RESMI_dataset_lama_20261031.md",
    "docs/_ARSIP_ANGKA_RESMI_20261029.md",
    # uji penjaga teks gambar (dibuat 2026-11-25)
    "tests/test_figure_text_parity.py",
    "tests/test_requirements_parity.py",
    "tests/test_qa_sidecar_portability.py",
    # penjaga integritas sitasi naskah (dibuat 2026-11-25)
    "tests/test_paper_citations.py",
    # penjaga multi-seed (tahap 12)
    "tests/test_multi_seed_guard.py",
    "tests/test_multi_seed_report.py",
    # penjaga tabel CSV + indeks decision log (2026-11-26)
    "tests/test_tabel_csv.py",
    "tests/test_decision_log_index.py",
    # indeks 47 skrip (dibuat 2026-11-25)
    "backend/scripts/README.md",
    # berkas kelengkapan repo (tahap 6)
    "LICENSE", "NOTICE.md", "CONTRIBUTING.md", "CITATION.cff", ".env.example",
    # CI (tahap 8)
    ".github/workflows/ci.yml",
    # reproduksi sekali jalan + catatan perubahan + alat vault (2026-11-26)
    "scripts/reproduce.sh",
    "CHANGELOG.md",
    ".gitattributes",
    "tools/graphify_tidy_view.py",
    "tools/obsidian_graph_tidy.py",
]

# berkas milik repo publikasi ini sendiri (jangan dipangkas walau tidak ada di sumber)
PROTECTED = {
    "tools/sync_dari_proyek.py",
    "backend/scripts/README.md",
    "configs/_arsip/README.md",
    # paket verifikasi: dibuat langsung di repo ini, tidak berasal dari proyek kerja
    "scripts/verifikasi_cepat.py",
    "docs/DATASET.md",
    "dataset/uji_verifikasi/manifest.json",
    "dataset/uji_verifikasi/README.md",
    "dataset/splits/README.md",
}

RESULTS = [
    "results/exp_004/analisis_bab4.json",
    "results/exp_004/analisis_bab4_perpatch.npz",
    "results/exp_004/eval_test.json",
    "results/exp_004/eval_cmp_edsr.json",
    "results/exp_004/eval_cmp_espcn.json",
    "results/exp_004/eval_cmp_vdsr.json",
    "results/exp_004/per_patch_test.npz",
    # pengulangan multi-seed (tahap 12)
    "results/exp_004/multi_seed.json",
    "results/exp_004/eval_test_s42.json",
    "results/exp_004/eval_test_s43.json",
    "results/exp_004/eval_test_s44.json",
    "results/exp_004/per_patch_s42.npz",
    "results/exp_004/per_patch_s43.npz",
    "results/exp_004/per_patch_s44.npz",
    # tabel Bab IV dalam bentuk mesin-terbaca (audit C6)
    "results/exp_004/tabel_4_1_biaya.csv",
    "results/exp_004/tabel_4_2_perbandingan.csv",
    "results/exp_004/tabel_4_3_wilcoxon.csv",
    "results/exp_004/tabel_4_4_tekstur.csv",
    "results/exp_004/tabel_4_5_per_tanggal.csv",
    "results/exp_002/eval_test.json",
    "results/exp_003/eval_test.json",
]

# Naskah TA TIDAK dipublikasikan: repo ini untuk verifikasi program, bukan laporan.
PAPER: list[tuple[str, str]] = []
FIGURES = [
    ("Obsidian/10_Paper/gambar/gambar_3_1_arsitektur.png", "docs/gambar/gambar_3_1_arsitektur.png"),
    ("Obsidian/10_Paper/gambar/gambar_3_2_pipeline.png", "docs/gambar/gambar_3_2_pipeline.png"),
    ("Obsidian/10_Paper/gambar/gambar_4_1_kurva_latih_ee.png", "docs/gambar/gambar_4_1_kurva_latih_ee.png"),
    ("Obsidian/10_Paper/gambar/gambar_4_2_perbandingan_ee.png", "docs/gambar/gambar_4_2_perbandingan_ee.png"),
    ("Obsidian/10_Paper/gambar/gambar_4_3_uji_berpasangan_ee.png", "docs/gambar/gambar_4_3_uji_berpasangan_ee.png"),
    # gambar_4_4_gui.png TIDAK disertakan: itu tangkapan layar GUI dataset lama
    # (localhost:8501, "win-rate 99,96 % · 24.593 patch") yang bertentangan dengan
    # angka yang dilaporkan. Perlu screenshot baru dari app_hasil_ee.py.
]


def tracked(src: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(src), "ls-files"], capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def wanted(rel: str, src: Path) -> bool:
    if rel in EXCLUDE_FILES or rel in EXCLUDE_DOCS:
        return False
    # skrip probe/debug lokal, bukan bagian publikasi
    name = rel.rsplit("/", 1)[-1]
    if rel.startswith("backend/scripts/") and name.startswith("_"):
        return False
    if rel.startswith("backend/") and (name.startswith("debug_") or name.startswith("diagnosa_")):
        return False
    if any(rel.startswith(d) for d in EXCLUDE_DOC_DIRS):
        return False
    if any(rel == p or rel.startswith(p + "/") or rel.startswith(p) for p in EXCLUDE_PREFIXES):
        return False
    if rel.startswith("dataset/") and not (
        rel.startswith("dataset/splits") or rel.startswith("dataset/metadata/cloud_reports")
    ):
        return False
    if rel.startswith("results/") and rel not in RESULTS:
        return False
    path = src / rel
    return path.is_file() and path.stat().st_size <= MAX_BYTES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=r"G:/TA/Anthel", help="folder proyek kerja")
    ap.add_argument("--prune", action="store_true",
                    help="hapus berkas di repo ini yang sudah tidak ada di proyek kerja "
                         "(hanya untuk backend/scripts, configs, tests, docs)")
    args = ap.parse_args()
    src = Path(args.source)
    if not (src / ".git").exists():
        print(f"bukan git repo: {src}", file=sys.stderr)
        return 1

    copied = 0
    candidates = [f for f in tracked(src) if wanted(f, src)]
    for extra in EXTRA + RESULTS:
        if extra not in candidates:
            candidates.append(extra)

    for rel in candidates:
        sp = src / rel
        if not sp.is_file() or sp.stat().st_size > MAX_BYTES:
            continue
        dp = REPO / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)
        copied += 1

    for src_rel, dst_rel in PAPER + FIGURES:
        sp = src / src_rel
        if not sp.is_file():
            continue
        dp = REPO / dst_rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)
        copied += 1

    dihapus = 0
    if args.prune:
        # Folder yang isinya mengikuti proyek kerja sepenuhnya. Hasil sinkron
        # tidak boleh menyimpan berkas yang sudah diarsipkan di sumber.
        #
        # `outputs/` dan `dataset/uji_verifikasi/` SENGAJA tidak ikut dipangkas:
        # keduanya disiapkan langsung di repo ini (checkpoint + subset patch) agar
        # repo dapat dijalankan tanpa dataset 1,5 GB.
        SKIP_PREFIX = ("outputs/", "dataset/uji_verifikasi/", "results/uji_verifikasi/")
        for sub in ("backend/scripts", "configs", "tests", "scripts", "notebooks", "dataset"):
            d = REPO / sub
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(REPO).as_posix()
                if rel in PROTECTED or rel.startswith(SKIP_PREFIX):
                    continue
                if (src / rel).is_file():
                    continue
                f.unlink()
                dihapus += 1
        for f in sorted((REPO / "docs").glob("*.md")):
            rel = f.relative_to(REPO).as_posix()
            if rel in PROTECTED or (src / rel).is_file():
                continue
            if rel.split("/")[-1] in {Path(p).name for p in EXTRA}:
                continue
            f.unlink()
            dihapus += 1

    print(f"{copied} berkas disinkronkan dari {src}")
    if args.prune:
        print(f"{dihapus} berkas dihapus dari repo (tidak ada lagi di sumber)")
    print("selanjutnya: git add -A && git commit -m '...' && git push")
    return 0


if __name__ == "__main__":
    sys.exit(main())
