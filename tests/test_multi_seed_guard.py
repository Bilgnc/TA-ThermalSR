"""Penjaga pengulangan multi-seed pada skrip latih.

Masalah yang dijaga: `--seed 43` tanpa `--checkpoint-dir` akan menulis ke folder
run utama (`outputs/checkpoints/exp_004`) dan menimpa `best_model.pth` resmi
(epoch 19, PSNR 55,579 dB) — dilarang oleh AGENTS.md butir 4 ("jangan pernah
mengubah hasil/angka"). Skrip harus menolak, bukan diam-diam menimpa.

Tes ini memanggil skrip dengan `--epochs 1` supaya tidak benar-benar melatih bila
penjaga gagal bekerja; penolakan terjadi sebelum dataset dimuat.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKRIP = os.path.join(PROJECT_ROOT, "backend", "scripts", "train_exp_001.py")
CONFIG = os.path.join(PROJECT_ROOT, "configs", "exp_004.yaml")

skip_tanpa_lingkungan = pytest.mark.skipif(
    not (os.path.exists(SKRIP) and os.path.exists(CONFIG)),
    reason="skrip atau config tidak ada")


def _jalankan(*extra, timeout=180):
    return subprocess.run([sys.executable, "-u", SKRIP, *extra],
                          cwd=PROJECT_ROOT, capture_output=True, text=True,
                          timeout=timeout)


@skip_tanpa_lingkungan
def test_skrip_menawarkan_opsi_seed():
    """Opsi harus ada — tanpanya pengulangan multi-seed tidak mungkin dijalankan."""
    res = _jalankan("--help", timeout=120)
    assert res.returncode == 0, res.stderr[-400:]
    assert "--seed" in res.stdout
    assert "--checkpoint-dir" in res.stdout


@skip_tanpa_lingkungan
def test_seed_tanpa_checkpoint_dir_ditolak():
    res = _jalankan("--config", CONFIG, "--seed", "43", "--epochs", "1")
    assert res.returncode == 2, (
        f"seharusnya ditolak dengan kode 2, dapat {res.returncode}\n"
        f"{res.stdout[-600:]}{res.stderr[-400:]}")
    gab = res.stdout + res.stderr
    assert "DITOLAK" in gab
    assert "checkpoint-dir" in gab
    # pesan harus menyebutkan folder terpisah yang disarankan
    assert "exp_004_s43" in gab


@skip_tanpa_lingkungan
def test_pesan_penolakan_tidak_menyebut_folder_utama_sebagai_tujuan():
    """Pesan tidak boleh menyesatkan pembaca ke folder run utama."""
    res = _jalankan("--config", CONFIG, "--seed", "7", "--epochs", "1")
    assert res.returncode == 2
    gab = res.stdout + res.stderr
    assert "outputs/checkpoints/exp_004_s7" in gab
