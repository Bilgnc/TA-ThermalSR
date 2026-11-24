r"""Bangun paket demo "bawa ke laptop" (Windows, offline, tanpa GPU).

Paket yang dihasilkan berisi: kode program, Python portabel, semua wheel offline,
aset demo pra-hitun (demo_bundle), checkpoint, metrik, dan panduan START_HERE.md.
Di laptop cukup: ekstrak -> `setup_demo.bat` (sekali, tanpa internet) -> `run_demo.bat`.

Usage:
    # paket lengkap (unduh Python portabel + wheel bila belum ada), lalu zip
    .venv\Scripts\python.exe backend\scripts\make_demo_package.py --zip

    # bangun ulang cepat memakai wheel yang sudah ada di folder keluaran sebelumnya
    .venv\Scripts\python.exe backend\scripts\make_demo_package.py ^
        --wheels-src G:\TA\dist\_build\TA_Demo\WHEELS --no-download --zip

GOTCHA yang sudah ditangani (jangan "diperbaiki" tanpa alasan):
  * pip harus dipanggil dengan path Windows (`G:/TA/...`), BUKAN path MSYS (`/g/TA/...`),
    karena Windows menerjemahkan `/g/TA` menjadi `G:\g\TA` -> wheel mendarat di folder salah.
  * Python embeddable butuh `import site` diaktifkan pada `python3xx._pth`, dan pip
    dipasang dengan mengekstrak `pip-*.whl` ke `Lib\site-packages` (distribusi embeddable
    tidak menyertakan pip).
  * `PYTHONNOUSERSITE=1` wajib saat memasang/menjalankan: tanpa itu paket dari
    `%APPDATA%\Python\...\site-packages` milik Windows pengguna ikut terpakai
    (torch bisa dianggap "sudah terpasang" padahal bukan dari paket).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TPL = os.path.join(ROOT, "scripts", "demo_package")

# kode yang dibutuhkan saat menjalankan GUI dari paket
CODE_DIRS = ("backend", "frontend", "configs", "scripts", "tests", "docs")
CODE_FILES = ("requirements-cpu.txt", "requirements-demo.txt", "requirements-lock.txt",
              "start.bat", "README.md")
# aset yang wajib ada agar demo tidak menghitung ulang
# Sumber checkpoint = protokol bicubic (2026-10-29). Tujuan tetap path lama
# supaya GUI hasil paket (outputs/checkpoints/...) tidak perlu diubah.
CHECKPOINTS = (
    (r"outputs\checkpoints_qa\best_model.pth", r"outputs\checkpoints\best_model.pth"),
    (r"outputs\checkpoints_qa\training_history.json", r"outputs\checkpoints\training_history.json"),
    (r"outputs\checkpoints_cmp_edsr_qa\best_model.pth", r"outputs\checkpoints\cmp_edsr\best_model.pth"),
    (r"outputs\checkpoints_cmp_espcn_qa\best_model.pth", r"outputs\checkpoints\cmp_espcn\best_model.pth"),
)
# gambar cadangan statis (nama ramah untuk dibuka manual)
STATIC_FIGS = {
    "G1_arsitektur.png": "arsitektur_residual_thermal_sr*.png",
    "G2_alur_pipeline.png": "alur_pipeline_penelitian_*.png",
    "G4_perbandingan_visual.png": "perbandingan_visual_4x_val_*.png",
    "G6_uji_berpasangan.png": "uji_berpasangan_val_*.png",
    "G7_qc_nyata.png": "qc_cloud_mask_nyata_*.png",
    "G7_qc_demo.png": "qc_cloud_mask_demo_*.png",
}
STATIC_DOCS = ("Laporan_TA_Bab_I_Pendahuluan.docx", "Laporan_TA_Bab_I_Pendahuluan.pdf",
               "Report_TA_Skripsi.pdf", "supervisor_brief_qa_reexport.pdf")


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("  $", " ".join(cmd[:6]), "..." if len(cmd) > 6 else "")
    return subprocess.run(cmd, text=True, **kw)


def sha256(path: str, blok: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (b := f.read(blok)):
            h.update(b)
    return h.hexdigest()


def copytree(src: str, dst: str) -> tuple[int, float]:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "*.pth")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ignore)
    n = sum(len(fs) for _, _, fs in os.walk(dst))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(dst) for f in fs)
    return n, sz / 1024 / 1024


def main() -> int:
    ap = argparse.ArgumentParser(description="Bangun paket demo laptop")
    ap.add_argument("--out", default=r"G:\TA\dist", help="folder keluaran")
    ap.add_argument("--python-version", default="3.14.0")
    ap.add_argument("--no-download", action="store_true",
                    help="jangan unduh Python/wheel (wajib ada di --wheels-src / cache)")
    ap.add_argument("--wheels-src", default=None,
                    help="folder wheel yang sudah ada (disalin, bukan diunduh)")
    ap.add_argument("--zip", action="store_true", help="bungkus jadi satu .zip")
    ap.add_argument("--name", default=None, help="nama folder paket")
    args = ap.parse_args()

    pyver = args.python_version
    name = args.name or "TA_Demo"
    out_dir = os.path.abspath(args.out)
    build = os.path.join(out_dir, "_build", name)
    wheels = os.path.join(build, "WHEELS")
    os.makedirs(wheels, exist_ok=True)
    t0 = time.time()
    print(f"== Paket demo: {build}")

    # ---------- 1. Python portabel ----------
    pydir = os.path.join(build, "PYTHON")
    if not os.path.exists(os.path.join(pydir, "python.exe")):
        cache = os.path.join(out_dir, "_build", f"python-{pyver}-embed-amd64.zip")
        if not os.path.exists(cache):
            if args.no_download:
                raise SystemExit(f"tidak ada {cache} dan --no-download aktif")
            url = (f"https://www.python.org/ftp/python/{pyver}/"
                   f"python-{pyver}-embed-amd64.zip")
            print(f"  unduh {url}")
            urllib.request.urlretrieve(url, cache)
        os.makedirs(pydir, exist_ok=True)
        with zipfile.ZipFile(cache) as z:
            z.extractall(pydir)
        # aktifkan site-packages supaya pip & paket bisa dipasang
        pth = next(f for f in os.listdir(pydir) if f.endswith("._pth"))
        p = os.path.join(pydir, pth)
        open(p, "w", encoding="utf-8").write(
            open(p, encoding="utf-8").read().replace("#import site", "import site"))
        print(f"  Python {pyver} portabel siap ({pth} diaktifkan)")
    else:
        print("  Python portabel: sudah ada")

    # ---------- 2. wheel offline ----------
    n_whl = len([f for f in os.listdir(wheels) if f.endswith(".whl")]) if os.path.isdir(wheels) else 0
    if args.wheels_src:
        src = os.path.abspath(args.wheels_src)
        copied = 0
        for f in os.listdir(src):
            if f.endswith(".whl") and not os.path.exists(os.path.join(wheels, f)):
                shutil.copy2(os.path.join(src, f), os.path.join(wheels, f))
                copied += 1
        print(f"  wheel: {copied} disalin dari {src}")
    if not n_whl and not args.no_download:
        # pip HARUS dipanggil dengan path Windows (lihat docstring)
        cmd = [sys.executable, "-m", "pip", "download", "--only-binary=:all:",
               "--platform", "win_amd64", "--python-version",
               f"{pyver.rsplit('.', 1)[0]}", "--implementation", "cp",
               "--dest", wheels, "-r",
               os.path.join(ROOT, "requirements-demo.txt")]
        res = run(cmd, cwd=ROOT, capture_output=True)
        if res.returncode != 0:
            print(res.stdout[-1500:], res.stderr[-800:])
            raise SystemExit("unduh wheel gagal")
    # pip & setuptools ikut dibutuhkan untuk bootstrap offline
    if not any(f.startswith("pip-") for f in os.listdir(wheels)):
        run([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
             "--platform", "win_amd64", "--python-version", f"{pyver.rsplit('.', 1)[0]}",
             "--implementation", "cp", "--dest", wheels, "pip", "setuptools", "wheel"],
            cwd=ROOT, capture_output=True)
    n_whl = len([f for f in os.listdir(wheels) if f.endswith(".whl")])
    print(f"  wheel offline: {n_whl} berkas")

    # ---------- 3. kode + aset ----------
    for folder in CODE_DIRS:
        n, mb = copytree(os.path.join(ROOT, folder), os.path.join(build, folder))
        print(f"  {folder:<10} {n:>4} berkas {mb:>7.1f} MB")
    for f in CODE_FILES:
        s = os.path.join(ROOT, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(build, f))
    n, mb = copytree(os.path.join(ROOT, "demo_bundle"), os.path.join(build, "demo_bundle"))
    print(f"  {'demo_bundle':<10} {n:>4} berkas {mb:>7.1f} MB")
    for src, dst in CHECKPOINTS:
        s, d = os.path.join(ROOT, src), os.path.join(build, dst)
        if os.path.exists(s):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
    gsrc = os.path.join(ROOT, "outputs", "graphics")
    if os.path.isdir(gsrc):
        gdst = os.path.join(build, "outputs", "graphics")
        os.makedirs(gdst, exist_ok=True)
        for f in os.listdir(gsrc):
            shutil.copy2(os.path.join(gsrc, f), os.path.join(gdst, f))
    msrc = os.path.join(ROOT, "results", "metrics")
    mdst = os.path.join(build, "results", "metrics")
    # Bersihkan dulu: build lama bisa menyisakan berkas yang sekarang dilarang.
    if os.path.isdir(mdst):
        shutil.rmtree(mdst)
    os.makedirs(mdst, exist_ok=True)
    # Jangan ikutkan metrik protokol lama / subset: paket demo hanya boleh
    # membawa angka resmi protokol bicubic, supaya tidak ada 57,04 dB atau
    # final_results.json (subset 64 patch, dilarang dikutip) yang beredar.
    # Daftar putih: hanya angka resmi protokol bicubic + baseline + uji buta.
    # Semua berkas lain (protokol lama, subset, dump sementara) tidak ikut.
    # baseline_results.json (PSNR 16,21) dan hasil_uji_buta.json (DRY_RUN,
    # PSNR 21,22) adalah sisa prototipe awal: skalanya beda dan bertentangan
    # dengan 60,05 dB, jadi tidak boleh ikut paket demo.
    _resmi = {
        "paired_comparison_qa_val_full.json",
        "final_results_qa_val_full.json",
        "final_results_qa_val_full.meta.json",
        "final_results_edsr_qa_val_full.json",
        "final_results_edsr_qa_val_full.meta.json",
        "final_results_espcn_qa_val_full.json",
        "final_results_espcn_qa_val_full.meta.json",
    }
    for f in sorted(os.listdir(msrc)):
        if f in _resmi:
            shutil.copy2(os.path.join(msrc, f), os.path.join(mdst, f))
    for d in ("dataset/raw/landsat_java", "dataset/raw/era5_java",
              "dataset/processed/patches/train", "dataset/processed/patches/val",
              "results/full_java", "outputs/sr_fullscene"):
        os.makedirs(os.path.join(build, *d.split("/")), exist_ok=True)

    # ---------- 4. cadangan statis (LIHAT_HASIL) ----------
    import glob
    L = os.path.join(build, "LIHAT_HASIL")
    for sub in ("laporan", "gambar", "peta"):
        os.makedirs(os.path.join(L, sub), exist_ok=True)
    for f in STATIC_DOCS:
        s = os.path.join(ROOT, "results", "dokumen", f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(L, "laporan", f))
    for alias, pat in STATIC_FIGS.items():
        hits = sorted(glob.glob(os.path.join(ROOT, "results", "figures", pat)))
        if hits:
            shutil.copy2(hits[-1], os.path.join(L, "gambar", alias))
    for f in ("peta_java_sr_v10.png", "peta_java_preview.png"):
        s = os.path.join(ROOT, "demo_bundle", "peta", f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(L, "peta", f))

    # ---------- 5. skrip & panduan dari template ----------
    for f in os.listdir(TPL):
        shutil.copy2(os.path.join(TPL, f), os.path.join(build, f))

    # ---------- 6. MANIFEST ----------
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(build) for f in fs]
    total = sum(os.path.getsize(f) for f in files)
    lines = [f"MANIFEST PAKET DEMO TA - dibuat {datetime.now():%Y-%m-%d %H:%M}",
             f"Total: {len(files)} berkas, {total/1024/1024:.1f} MB", "",
             "RINCIAN PER FOLDER:"]
    groups: dict[str, list] = {}
    for f in files:
        top = os.path.relpath(f, build).split(os.sep)[0]
        g = groups.setdefault(top, [0, 0])
        g[0] += 1
        g[1] += os.path.getsize(f)
    for k in sorted(groups, key=lambda k: -groups[k][1]):
        n, sz = groups[k]
        lines.append(f"  {k:<22} {n:>5} berkas  {sz/1024/1024:>8.1f} MB")
    lines += ["", "BERKAS PENTING (sha256):"]
    for rel in ("outputs/checkpoints/best_model.pth", "demo_bundle/manifest.json",
                "results/metrics/final_results_bicubic_val_full.json",
                 "results/metrics/final_results_bicubic_val_full.meta.json", "START_HERE.md",
                "setup_demo.bat", "run_demo.bat", "PYTHON/python.exe"):
        p = os.path.join(build, *rel.split("/"))
        lines.append(f"  {sha256(p)[:32]}...  {rel}" if os.path.exists(p)
                     else f"  (tidak ada)      {rel}")
    open(os.path.join(build, "MANIFEST.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"  MANIFEST.txt: {len(files)} berkas, {total/1024/1024:.1f} MB")
    print("\n".join(lines[:9]))

    # ---------- 7. zip ----------
    if args.zip:
        stem = os.path.join(out_dir, f"{name}_Laptop_{datetime.now():%Y%m%d}")
        zpath = shutil.make_archive(stem, "zip", root_dir=os.path.dirname(build),
                                    base_dir=name)
        print(f"\nZIP: {zpath} ({os.path.getsize(zpath)/1024/1024:.1f} MB) "
              f"sha256 {sha256(zpath)[:32]}...")
    print(f"\nSELESAI dalam {time.time()-t0:.0f} detik. Paket: {build}")
    print("Di laptop: ekstrak -> setup_demo.bat (sekali, offline) -> run_demo.bat")
    return 0


if __name__ == "__main__":
    sys.exit(main())