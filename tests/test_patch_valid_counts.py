"""Uji `patch_valid_counts` — pengganti integral image yang boros memori.

Kejadian nyata (2026-10-28): preprocessing scene Landsat 13486x37108 gagal dengan
`numpy._core._exceptions._ArrayMemoryError: Unable to allocate 3.73 GiB` karena
integral image float64 seukuran scene. Block-sum memakai memori O(n_h x n_w).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.data.cloud_masking import patch_valid_counts  # noqa: E402


def _mask(h=96 * 3, w=96 * 4, seed=0, p=0.7):
    rng = np.random.default_rng(seed)
    return rng.random((h, w)) < p


def test_sama_dengan_perhitungan_naif():
    mask = _mask()
    counts = patch_valid_counts(mask, 96)
    assert counts.shape == (3, 4)
    for r in range(3):
        for c in range(4):
            acuan = mask[r * 96:(r + 1) * 96, c * 96:(c + 1) * 96].sum()
            assert counts[r, c] == acuan


def test_sama_dengan_integral_image():
    """Referensi silang: metode integral image (yang lama) memberi angka identik."""
    mask = _mask(seed=7)
    counts = patch_valid_counts(mask, 96)
    h, w = mask.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.int64)
    np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1, out=integral[1:, 1:])
    for r in range(counts.shape[0]):
        for c in range(counts.shape[1]):
            y0, x0 = r * 96, c * 96
            y1, x1 = y0 + 96, x0 + 96
            nilai = (integral[y1, x1] - integral[y0, x1]
                     - integral[y1, x0] + integral[y0, x0])
            assert counts[r, c] == nilai


def test_sisa_piksel_yang_tidak_habis_dibagi_dipotong():
    mask = np.ones((200, 200), dtype=bool)
    counts = patch_valid_counts(mask, 96)
    assert counts.shape == (2, 2)          # 200 // 96 == 2
    assert counts.sum() == 4 * 96 * 96     # sisa 8 px di kanan/bawah diabaikan


def test_mask_semua_valid_dan_semua_invalid():
    assert (patch_valid_counts(np.ones((96, 96), bool), 96) == 96 * 96).all()
    assert (patch_valid_counts(np.zeros((96, 96), bool), 96) == 0).all()


def test_menolak_citra_lebih_kecil_dari_patch_dan_mask_3d():
    with pytest.raises(ValueError):
        patch_valid_counts(np.ones((50, 50), bool), 96)
    with pytest.raises(ValueError):
        patch_valid_counts(np.ones((96, 96, 3), bool), 96)


def test_skrip_preprocessing_tidak_lagi_memakai_integral_image():
    src = open(os.path.join(ROOT, "backend", "scripts", "preprocess_java_patches.py"),
               encoding="utf-8").read()
    assert "valid_integral" not in src
    assert "patch_valid_counts(vm_bool, PATCH_SIZE_HR)" in src