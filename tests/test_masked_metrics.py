"""Uji `masked_metrics`: metrik HANYA pada piksel valid (bug PSNR terdongkrak).

Bug yang dijaga di sini: versi GUI lama menolkan prediksi DAN target di piksel
invalid, lalu memanggil `calculate_metrics` tanpa mask. Akibatnya galat di
piksel awan/NoData menjadi 0 sehingga PSNR/SSIM naik palsu — bertentangan
dengan aturan "piksel awan tidak dihitung".
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.evaluation.evaluator import calculate_metrics, masked_metrics  # noqa: E402


def _dasar(h=16, w=16, seed=0):
    rng = np.random.default_rng(seed)
    target = rng.random((h, w, 3)).astype(np.float32)
    pred = np.clip(target + rng.normal(0, 0.02, target.shape), 0, 1).astype(np.float32)
    return pred, target


def test_piksel_invalid_berbuat_salah_besar_tidak_menurunkan_psnr():
    """Piksel invalid diberi galat ekstrem: PSNR pada piksel valid harus sama."""
    pred, target = _dasar()
    mask = np.ones((16, 16), dtype=bool)
    mask[:, :8] = False                      # separuh kiri "awan"

    m_valid, frac = masked_metrics(pred, target, mask)
    # versi lama: nolkan kedua citra di piksel invalid lalu hitung tanpa mask
    pm, tm = pred.copy(), target.copy()
    pm[~mask] = 0.0
    tm[~mask] = 0.0
    m_lama = calculate_metrics(pm, tm)

    # citra di piksel invalid dibuat sangat salah, tetapi tidak boleh berpengaruh
    pred_rusak = pred.copy()
    pred_rusak[~mask] = 0.99

    m_rusak, frac2 = masked_metrics(pred_rusak, target, mask)
    assert frac == pytest.approx(0.5) and frac2 == pytest.approx(0.5)
    assert m_rusak["PSNR"] == pytest.approx(m_valid["PSNR"], abs=1e-9)
    assert m_rusak["MAE"] == pytest.approx(m_valid["MAE"], abs=1e-12)
    # dan versi lama memang MENGGEMBUNGKAN PSNR (bukti bug)
    assert m_lama["PSNR"] > m_valid["PSNR"] + 1.0


def test_mask_lebih_kecil_dipad_dengan_false():
    """Citra sudah dipad ke kelipatan 4, mask masih ukuran asli -> harus aman."""
    pred, target = _dasar(16, 16)
    mask = np.ones((14, 15), dtype=bool)
    m, frac = masked_metrics(pred, target, mask)
    assert np.isfinite(m["PSNR"])
    assert frac == pytest.approx(14 * 15 / (16 * 16))


def test_tanpa_mask_sama_dengan_calculate_metrics():
    pred, target = _dasar()
    m1, frac = masked_metrics(pred, target, None)
    m2 = calculate_metrics(pred, target)
    assert frac == 1.0
    assert m1["PSNR"] == pytest.approx(m2["PSNR"])


def test_mask_semua_false_menolak_dihitung():
    pred, target = _dasar()
    with pytest.raises(ValueError):
        masked_metrics(pred, target, np.zeros((16, 16), dtype=bool))


def test_mask_lebih_besar_ditolak():
    pred, target = _dasar(12, 12)
    with pytest.raises(ValueError):
        masked_metrics(pred, target, np.ones((20, 20), dtype=bool))

def test_ssim_tetap_hitung_saat_ada_nan_di_piksel_invalid():
    """Regresi 2026-10-28: NaN di area invalid tidak boleh membuat SSIM nan.

    SSIM memakai jendela gaussian pada array penuh -> NaN menyebar ke piksel
    valid di sekitarnya. Bukti nyata: 8 dari 60 patch validasi dataset baru
    berisi NaN di dalam mask, sehingga SSIM epoch menjadi nan.
    """
    from src.evaluation.evaluator import calculate_metrics

    rng = np.random.default_rng(0)
    tgt = rng.random((96, 96)).astype(np.float32)
    pred = np.clip(tgt + rng.normal(0, 0.01, tgt.shape), 0, 1).astype(np.float32)
    mask = np.ones((96, 96), dtype=bool)
    mask[:, :20] = False

    tgt_nan, pred_nan = tgt.copy(), pred.copy()
    tgt_nan[~mask] = np.nan          # seperti dataset: HR invalid = NaN
    pred_nan[~mask] = np.nan         # prediksi ikut dinolkan/NaN di sana

    m = calculate_metrics(pred_nan, tgt_nan, valid_mask=mask)
    assert np.isfinite(m["SSIM"]), f"SSIM harus finite, dapat {m['SSIM']}"
    assert 0.0 <= m["SSIM"] <= 1.0
    assert np.isfinite(m["PSNR"]) and np.isfinite(m["MAE"])

    # tanpa valid_mask pun tidak boleh nan (mask internal dari np.isfinite)
    m2 = calculate_metrics(pred_nan, tgt_nan)
    assert np.isfinite(m2["SSIM"]), f"SSIM tanpa mask harus finite, dapat {m2['SSIM']}"


def test_prediksi_nan_memunculkan_peringatan():
    """NaN di PREDIKSI = tanda bug inferensi; jangan disembunyikan oleh mask."""
    from src.evaluation.evaluator import calculate_metrics
    tgt = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    rng = np.random.default_rng(1)
    pred = np.clip(tgt + rng.normal(0, 0.01, tgt.shape), 0, 1).astype(np.float32)
    pred[0, 0] = np.nan
    with pytest.warns(RuntimeWarning, match="NaN/Inf"):
        m = calculate_metrics(pred, tgt)
    assert np.isfinite(m["PSNR"])
