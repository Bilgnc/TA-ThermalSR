"""Uji penjaga: teks pada gambar Bab III tidak boleh memakai istilah dataset lama.

Bug yang dijaga (2026-11-25): `gambar_3_2_pipeline.png` dan `gambar_3_1_arsitektur.png`
yang tercetak di naskah masih menggambarkan pipeline dataset LAMA — "Cloud masking
QA_PIXEL", `configs/exp_001.yaml`, `evaluate_final.py`, patch 96, "mosaik Jawa" —
sementara Bab III menyatakan dataset EE (tanpa QA_PIXEL, patch 256, tanpa mosaik).
Gambar dan teks saling bertentangan, dan gambarnya yang salah.

Skrip gambar kini menyimpan seluruh teks yang digambar pada sidecar JSON (`teks`),
sehingga isi gambar dapat diperiksa tanpa membuka PNG.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(PROJECT_ROOT, "backend")
CKPT_EE = os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "exp_004", "best_model.pth")

# Frasa yang HANYA benar pada dataset lama (Landsat 9, patches_qa, patch 96).
# Catatan: kata "QA_PIXEL" sendiri tidak dilarang — diagram justru harus menyatakan
# bahwa band itu TIDAK tersedia ("tanpa QA_PIXEL"). Yang dilarang adalah klaim
# bahwa masking QA_PIXEL dijalankan.
TERLARANG = [
    "Cloud masking",
    "QA_PIXEL Collection 2",
    "bitmask 31",
    "exp_001.yaml",       # config dataset lama
    "evaluate_final.py",  # evaluator dataset lama (hard-code temp_max=100)
    "preprocess_java_patches.py",
    "96×96",
    "24×24",
    "24.593",
    "26.335",
    "Peta suhu Jawa",     # mosaik Jawa tidak dihasilkan pada dataset EE
    "Mosaik + gap-fill",
    "loss komposit",      # exp_004 memakai L1 murni
]


def _run(script, *extra, timeout=500):
    return subprocess.run([sys.executable, "-u", os.path.join(BACKEND, "scripts", script), *extra],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout)


def _meta(tmp_path, script):
    res = _run(script, "--outdir", str(tmp_path), "--dpi", "100")
    assert res.returncode == 0, res.stdout[-800:] + res.stderr[-500:]
    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert js, os.listdir(tmp_path)
    return json.loads(open(os.path.join(tmp_path, js[0]), encoding="utf-8").read())


def test_diagram_pipeline_sesuai_dataset_ee(tmp_path):
    meta = _meta(tmp_path, "make_pipeline_diagram.py")

    # 10 tahap = sama dengan daftar tahap di Bab III §3.9
    assert meta["n_steps"] == 10
    assert all(s.get("source") for s in meta["steps"])

    srcs = " ".join(s["source"] for s in meta["steps"])
    assert "preprocess_ee_patches.py" in srcs
    assert "evaluate_ee_patches.py" in srcs
    assert "residual_thermal_sr.py" in srcs
    assert "ee_256_split.json" in srcs

    konv = " ".join(meta["conventions"])
    assert "90 persen" in konv
    assert "DEC-021" in konv

    teks = " ".join(meta["teks"])
    for istilah in TERLARANG:
        assert istilah not in teks, f"istilah dataset lama muncul di Gambar 3.2: {istilah!r}"

    # angka Bab IV harus terbawa ke gambar
    assert "55,579" in teks and "54,067" in teks
    assert "904" in teks

    # dan harus jujur menyatakan QA_PIXEL tidak tersedia (bukan dipakai)
    assert "tanpa QA_PIXEL" in teks


@pytest.mark.skipif(
    not os.path.exists(CKPT_EE),
    reason="checkpoint exp_004 tidak ada (outputs/ di-gitignore)")
def test_diagram_arsitektur_sesuai_exp_004(tmp_path):
    meta = _meta(tmp_path, "make_architecture_diagram.py")

    assert meta["n_params"] == 1_182_913
    assert meta["num_residual_blocks"] == 8
    assert meta["features"] == 64
    assert meta["upscale_factor"] == 4
    # model resmi (exp_004), bukan checkpoint dataset lama
    assert meta["ckpt_epoch"] == 19
    assert meta["checkpoint"].endswith("exp_004/best_model.pth")
    # ukuran patch dari config, bukan hardcode 96/24
    assert meta["patch_size_lr"] == 64
    assert meta["patch_size_hr"] == 256
    assert meta["loss"] == "l1"
    assert meta["optimizer"] == "adamw"

    teks = " ".join(meta["teks"])
    assert "256×256" in teks
    assert "64×64" in teks
    assert "L1" in teks
    for istilah in ("QA_PIXEL", "loss komposit", "96×96", "24×24"):
        assert istilah not in teks, f"istilah dataset lama muncul di Gambar 3.1: {istilah!r}"
