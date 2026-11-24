"""Test untuk modul validasi upload manual (src/data/upload_validator.py).

Test ini memakai berkas nyata yang ada di proyek bila tersedia, dan berkas
buatan untuk menguji kasus kesalahan.
"""
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.upload_validator import (
    describe_supported_uploads,
    validate_era5_upload,
    validate_landsat_upload,
    validate_many,
    validate_npy_upload,
    validate_pairing,
    validate_upload,
    java_overlap_fraction,
    check_java_coverage,
    JAVA_LON_MIN,
    JAVA_LON_MAX,
    JAVA_LAT_MIN,
    JAVA_LAT_MAX,
)

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REAL_LANDSAT = os.path.join(
    _PROJECT_ROOT, "dataset", "raw", "landsat",
    "LC09_L2SP_118065_20260926_20260927_02_T1_ST_B10.TIF",
)
REAL_ERA5 = os.path.join(
    _PROJECT_ROOT, "dataset", "raw", "era5",
    "7e8155aed5aad46458d458adc5e08945.nc",
)


# ---------------------------------------------------------------------------
# Deskripsi berkas yang didukung
# ---------------------------------------------------------------------------

def test_describe_lists_three_formats():
    text = describe_supported_uploads()
    assert "Landsat Thermal" in text
    assert "ERA5" in text
    assert "NumPy" in text


def test_unsupported_extension_is_error():
    rep = validate_upload("gambar.jpg")
    assert not rep.usable
    assert any(f.code == "UNSUPPORTED_EXT" for f in rep.errors)


def test_missing_file_is_error():
    rep = validate_upload("tidak_ada.tif")
    assert not rep.usable
    assert any(f.code == "FILE_NOT_FOUND" for f in rep.errors)


# ---------------------------------------------------------------------------
# NumPy
# ---------------------------------------------------------------------------

def test_valid_npy():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npy")
        np.save(p, np.random.rand(32, 32, 3).astype(np.float32))
        rep = validate_npy_upload(p)
        assert rep.usable
        assert rep.summary["shape"] == [32, 32, 3]


def test_npy_bad_ndim():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npy")
        np.save(p, np.random.rand(4, 4, 4, 4).astype(np.float32))
        rep = validate_npy_upload(p)
        assert not rep.usable
        assert any(f.code == "NDIM" for f in rep.errors)


def test_npy_bad_channels():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npy")
        np.save(p, np.random.rand(16, 16, 7).astype(np.float32))
        rep = validate_npy_upload(p)
        assert not rep.usable
        assert any(f.code == "CHANNELS" for f in rep.errors)


def test_npy_mostly_nan():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npy")
        arr = np.full((32, 32), np.nan, dtype=np.float32)
        arr[0, 0] = 1.0
        np.save(p, arr)
        rep = validate_npy_upload(p)
        assert not rep.usable
        assert any(f.code == "MOSTLY_NAN" for f in rep.errors)


def test_npy_uint8_range_warns():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npy")
        np.save(p, np.random.randint(0, 255, (32, 32, 3)).astype(np.uint8))
        rep = validate_npy_upload(p)
        assert any(f.code == "RANGE_UINT8" for f in rep.warnings)


def test_npy_normalized_is_info():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npy")
        np.save(p, np.random.rand(32, 32).astype(np.float32))
        rep = validate_npy_upload(p)
        assert any(f.code == "RANGE_NORMALIZED" for f in rep.infos)


# ---------------------------------------------------------------------------
# Landsat (berkas nyata)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(REAL_LANDSAT), reason="berkas Landsat tidak ada")
def test_real_landsat_is_usable():
    rep = validate_landsat_upload(REAL_LANDSAT)
    assert rep.usable
    assert rep.summary["dtype"] is not None
    assert "valid_fraction" in rep.summary


@pytest.mark.skipif(not os.path.exists(REAL_LANDSAT), reason="berkas Landsat tidak ada")
def test_real_landsat_flags_coarse_resolution():
    """Scene lokal berukuran piksel ~655 m, harus diberi peringatan."""
    rep = validate_landsat_upload(REAL_LANDSAT)
    assert any(f.code == "RESOLUTION_COARSE" for f in rep.warnings)


# ---------------------------------------------------------------------------
# ERA5 (berkas nyata)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(REAL_ERA5), reason="berkas ERA5 tidak ada")
def test_real_era5_is_usable():
    rep = validate_era5_upload(REAL_ERA5)
    assert rep.usable
    assert rep.summary["dims"] == ["time", "latitude", "longitude"]
    assert rep.summary["n_timesteps"] == 30


# ---------------------------------------------------------------------------
# Pasangan
# ---------------------------------------------------------------------------

def _fake_report(name="x", usable=True):
    from src.data.upload_validator import ValidationReport
    r = ValidationReport(filename=name, file_type="uji")
    r.usable = usable
    return r


def test_pairing_detects_temporal_mismatch():
    rep = validate_pairing(_fake_report("ls"), _fake_report("e5"),
                           "2026-09-26", "2026-04-15")
    assert not rep.usable
    assert any(f.code == "TEMPORAL_MISMATCH" for f in rep.errors)


def test_pairing_accepts_close_dates():
    rep = validate_pairing(_fake_report("ls"), _fake_report("e5"),
                           "2026-09-26", "2026-09-20")
    assert rep.usable
    assert rep.summary["temporal_gap_days"] == 6


def test_pairing_warns_medium_gap():
    rep = validate_pairing(_fake_report("ls"), _fake_report("e5"),
                           "2026-09-26", "2026-09-05")
    assert rep.usable
    assert any(f.code == "TEMPORAL_GAP" for f in rep.warnings)


def test_pairing_blocks_when_landsat_unusable():
    rep = validate_pairing(_fake_report("ls", usable=False), _fake_report("e5"))
    assert not rep.usable
    assert any(f.code == "LANDSAT_UNUSABLE" for f in rep.errors)


def test_pairing_missing_dates_warns():
    rep = validate_pairing(_fake_report("ls"), _fake_report("e5"))
    assert any(f.code == "DATE_MISSING" for f in rep.warnings)


# ---------------------------------------------------------------------------
# validate_many
# ---------------------------------------------------------------------------

def test_validate_many_returns_one_report_each():
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i in range(3):
            p = os.path.join(d, f"{i}.npy")
            np.save(p, np.random.rand(16, 16).astype(np.float32))
            paths.append(p)
        reps = validate_many(paths)
        assert len(reps) == 3
        assert all(r.usable for r in reps)


def test_report_to_text_contains_status():
    rep = validate_upload("gambar.jpg")
    text = rep.to_text()
    assert "TIDAK DAPAT DIPAKAI" in text
    assert "[ERROR]" in text


# ---------------------------------------------------------------------------
# Cakupan wilayah studi Pulau Jawa
# ---------------------------------------------------------------------------

class _Bounds:
    """Objek tiruan dengan atribut bounds rasterio."""
    def __init__(self, left, bottom, right, top):
        self.left, self.bottom, self.right, self.top = left, bottom, right, top


def test_java_overlap_full_inside():
    """Kotak di dalam Jawa harus overlap 1.0."""
    b = _Bounds(107.5, -7.0, 107.7, -6.8)
    assert java_overlap_fraction(b) == 1.0


def test_java_overlap_outside_sumatera():
    """Kotak di Sumatera harus overlap 0.0."""
    b = _Bounds(98.0, -2.0, 100.0, 0.0)
    assert java_overlap_fraction(b) == 0.0


def test_java_overlap_outside_kalimantan():
    b = _Bounds(114.5, 0.5, 116.0, 2.0)
    assert java_overlap_fraction(b) == 0.0


def test_java_overlap_partial():
    """Kotak yang setengah masuk Jawa harus overlap di antara 0 dan 1."""
    b = _Bounds(104.0, -8.0, 106.0, -6.0)
    f = java_overlap_fraction(b)
    assert 0.0 < f < 1.0


def test_java_overlap_east_java_inside():
    b = _Bounds(112.0, -8.0, 113.0, -7.0)
    assert java_overlap_fraction(b) == 1.0


def test_check_java_coverage_adds_inside_info():
    from src.data.upload_validator import ValidationReport
    rep = ValidationReport(filename="x.tif", file_type="uji")
    check_java_coverage(_Bounds(107.5, -7.0, 107.7, -6.8), rep)
    assert any(f.code == "INSIDE_JAVA" for f in rep.infos)
    assert rep.summary["java_overlap"] == 1.0


def test_check_java_coverage_warns_outside():
    from src.data.upload_validator import ValidationReport
    rep = ValidationReport(filename="x.tif", file_type="uji")
    check_java_coverage(_Bounds(98.0, -2.0, 100.0, 0.0), rep)
    assert any(f.code == "OUTSIDE_JAVA" for f in rep.warnings)


def test_java_bounds_are_sane():
    """Batas wilayah harus mencakup Jawa barat sampai timur."""
    assert JAVA_LON_MIN <= 105.5 and JAVA_LON_MAX >= 114.5
    assert JAVA_LAT_MIN <= -8.7 and JAVA_LAT_MAX >= -5.6


@pytest.mark.skipif(not os.path.exists(REAL_LANDSAT), reason="berkas Landsat tidak ada")
def test_real_landsat_is_inside_java():
    """Berkas Landsat proyek harus terdeteksi di dalam Pulau Jawa."""
    rep = validate_landsat_upload(REAL_LANDSAT)
    assert any(f.code == "INSIDE_JAVA" for f in rep.infos)
    assert rep.summary["java_overlap"] > 0.9


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
