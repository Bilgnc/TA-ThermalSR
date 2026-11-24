"""Uji protokol degradasi LR (kanonik: bicubic order-3 + anti_alias).

Latar: dataset yang dipakai sampai 2026-10-27 dibangun dengan **subsampling**
`hr[::4, ::4]` walaupun dokumen menyebut "bicubic downsample". Setelah audit,
protokol kanonik ditetapkan bicubic dan dataset akan dibangun ulang
(docs/dataset_rebuild_bicubic.md). Tes ini menjaga:

1. `make_lr(mode="bicubic")` benar-benar identik dengan skimage resize order=3.
2. `make_lr(mode="subsample")` tetap tersedia untuk mereproduksi dataset lama.
3. Piksel tidak valid TIDAK menyebar ke piksel valid (isi rata-rata valid dulu).
4. GUI memakai jalur yang sama (tidak ada definisi degradasi kedua).
"""
from __future__ import annotations

import ast
import os
import re
import sys

import numpy as np
import pytest
from skimage.transform import resize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.data.preprocessing import make_lr  # noqa: E402


def _patch(h=96, w=96, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((h, w, 1)).astype(np.float32) * 60.0


def test_bicubic_identik_dengan_resize_order3():
    hr = _patch()
    lr = make_lr(hr, 4, mode="bicubic")
    acuan = resize(hr, (24, 24, 1), order=3, anti_aliasing=True, preserve_range=True)
    assert lr.shape == (24, 24, 1)
    assert np.allclose(lr, acuan.astype(np.float32), atol=1e-6)


def test_subsample_tetap_tersedia_untuk_reproduksi_lama():
    hr = _patch()
    lr = make_lr(hr, 4, mode="subsample")
    assert lr.shape == (24, 24, 1)
    assert np.allclose(lr, hr[::4, ::4])


def test_bicubic_berbeda_jelas_dari_subsample():
    hr = _patch(seed=1)
    a = make_lr(hr, 4, mode="bicubic")
    b = make_lr(hr, 4, mode="subsample")
    assert not np.allclose(a, b, atol=1e-3)


def test_piksel_invalid_tidak_menyebar_ke_piksel_valid():
    """Nilai ekstrem di area tidak valid tidak boleh mempengaruhi LR piksel sah."""
    hr = _patch(seed=2)
    mask = np.ones((96, 96), dtype=bool)
    mask[:, :48] = False                      # separuh kiri 'awan'
    hr_bersih = hr.copy()
    hr_kotor = hr.copy()
    hr_kotor[~mask] = -999.0                  # nilai mengada-ada di area awan

    a = make_lr(hr_bersih, 4, mode="bicubic", valid_mask=mask)
    b = make_lr(hr_kotor, 4, mode="bicubic", valid_mask=mask)
    assert np.allclose(a, b, atol=1e-5), "nilai di area tidak valid merembes ke LR"
    # dan tanpa mask, nilai ekstrem itu memang merembes (bukti bahwa mask perlu)
    c = make_lr(hr_kotor, 4, mode="bicubic")
    assert not np.allclose(a, c, atol=1e-3)


def test_mask_lebih_kecil_dari_citra_dipad():
    hr = _patch()
    lr = make_lr(hr, 4, mode="bicubic", valid_mask=np.ones((90, 94), dtype=bool))
    assert lr.shape == (24, 24, 1)


def test_mode_tidak_dikenal_menolak():
    with pytest.raises(ValueError):
        make_lr(_patch(), 4, mode="lanczos")


def test_gui_memakai_jalur_degradasi_yang_sama():
    src = open(os.path.join(ROOT, "frontend", "app.py"), encoding="utf-8").read()
    assert "from src.data.preprocessing import make_lr as _make_lr_shared" in src
    m = re.search(r"def make_lr\(.*?\n(.*?)\ndef ", src, re.S)
    assert m, "fungsi make_lr GUI tidak ditemukan"
    assert 'mode="bicubic"' in m.group(1)


def test_skrip_preprocessing_default_bicubic():
    src = open(os.path.join(ROOT, "backend", "scripts", "preprocess_java_patches.py"),
               encoding="utf-8").read()
    m = re.search(r'TA_LR_MODE",\s*"([a-z]+)"', src)
    assert m and m.group(1) == "bicubic"
    # LR harus dihitung per patch lewat make_lr, bukan irisan hr[::4,::4] lagi
    assert "make_lr(hr_patch" in src
    assert "hr_filled[:" not in src