"""Uji portabilitas: pencarian berkas pendamping QA_PIXEL.

Bug yang dijaga (ditemukan oleh CI Linux pada 2026-11-25):
`find_qa_sidecar()` menyusun kandidat dengan ekstensi `.tif` HURUF KECIL.
Berkas unduhan langsung dari USGS memakai huruf besar
(`LC09_..._ST_B10.TIF` + `LC09_..._QA_PIXEL.TIF`). Di Windows `Path.exists()`
tidak peka huruf sehingga bug tersembunyi; di Linux (server kampus) sidecar
tidak ditemukan, `qa_available` menjadi False, dan masking QA_PIXEL tidak
berjalan padahal berkasnya ada.

Tes ini lulus di Windows baik sebelum maupun sesudah perbaikan, sehingga
penjaganya adalah CI Linux. Bila tes ini dijalankan di Linux sebelum perbaikan,
ia gagal.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.preprocessing import find_qa_sidecar  # noqa: E402


def _sentuh(path):
    path.write_bytes(b"x")
    return path


@pytest.mark.parametrize("ekstensi", [".tif", ".TIF"])
def test_sidecar_ditemukan_untuk_kedua_kapitalisasi(tmp_path, ekstensi):
    """Sidecar harus ditemukan baik ekstensinya huruf kecil maupun besar."""
    st = _sentuh(tmp_path / f"LC91170642023270LGN00_ST_B10{ekstensi}")
    qa = _sentuh(tmp_path / f"LC91170642023270LGN00_QA_PIXEL{ekstensi}")

    hasil = find_qa_sidecar(str(st))
    assert hasil is not None, (
        f"sidecar {qa.name} tidak ditemukan — pencarian tidak peka huruf besar/kecil")
    assert os.path.isfile(hasil)
    # nama berkas yang dikembalikan harus berkas QA, bukan ST_B10
    assert "QA_PIXEL" in os.path.basename(hasil).upper()
    assert os.path.basename(hasil).lower() == qa.name.lower()


def test_sidecar_campuran_kapitalisasi(tmp_path):
    """ST_B10 huruf besar + QA_PIXEL huruf kecil (atau sebaliknya) tetap ketemu."""
    st = _sentuh(tmp_path / "LC91170642023270LGN00_ST_B10.TIF")
    _sentuh(tmp_path / "LC91170642023270LGN00_QA_PIXEL.tif")

    hasil = find_qa_sidecar(str(st))
    assert hasil is not None
    assert os.path.isfile(hasil)


def test_tanpa_sidecar_mengembalikan_none(tmp_path):
    st = _sentuh(tmp_path / "LC91170642023270LGN00_ST_B10.TIF")
    assert find_qa_sidecar(str(st)) is None


def test_folder_tidak_ada_tidak_melempar_error(tmp_path):
    """Folder yang tidak ada harus menghasilkan None, bukan OSError."""
    assert find_qa_sidecar(str(tmp_path / "tidak_ada" / "X_ST_B10.TIF")) is None
