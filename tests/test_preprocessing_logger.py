"""Test untuk modul preprocessing_logger.

Memastikan catatan Obsidian dibuat dengan format yang benar dan
rekomendasi training dihasilkan sesuai kualitas data.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.preprocessing_logger import (
    log_preprocessing_result,
    log_from_eda_results,
    _classify_quality,
    _recommendations,
    _obsidian_log_dir,
)


# ---------------------------------------------------------------------------
# Klasifikasi kualitas
# ---------------------------------------------------------------------------

def test_quality_baik():
    assert _classify_quality(0.95, 0.05) == "BAIK"

def test_quality_layak():
    assert _classify_quality(0.75, 0.25) == "LAYAK"

def test_quality_marjinal():
    assert _classify_quality(0.60, 0.40) == "MARJINAL"

def test_quality_tidak_layak():
    assert _classify_quality(0.30, 0.70) == "TIDAK_LAYAK"


# ---------------------------------------------------------------------------
# Rekomendasi
# ---------------------------------------------------------------------------

def test_recommendation_tidak_layak():
    recs = _recommendations(0.30, 0.70, 10, 40, 25, 5, "landsat")
    assert any("tidak layak" in r.lower() for r in recs)

def test_recommendation_baik():
    recs = _recommendations(0.95, 0.05, 12, 37, 25, 3, "landsat")
    assert any("baik" in r.lower() for r in recs)

def test_recommendation_fill_tinggi():
    recs = _recommendations(0.75, 0.25, 10, 40, 25, 5, "landsat")
    assert any("fill fraction tinggi" in r.lower() for r in recs)

def test_recommendation_suhu_tidak_wajar():
    recs = _recommendations(0.95, 0.05, -50, 80, 25, 5, "landsat")
    assert any("tidak wajar" in r.lower() for r in recs)

def test_recommendation_std_rendah():
    recs = _recommendations(0.95, 0.05, 24, 26, 25, 0.5, "landsat")
    assert any("std deviasi sangat rendah" in r.lower() for r in recs)

def test_recommendation_era5_role():
    recs = _recommendations(0.95, 0.05, 10, 40, 25, 5, "era5")
    assert any("auxiliary" in r.lower() for r in recs)

def test_recommendation_landsat_role():
    recs = _recommendations(0.95, 0.05, 10, 40, 25, 5, "landsat")
    assert any("target hr" in r.lower() for r in recs)


# ---------------------------------------------------------------------------
# Pembuatan catatan Obsidian
# ---------------------------------------------------------------------------

def test_log_creates_markdown_file():
    """Catatan Markdown harus dibuat di vault Obsidian."""
    path = log_preprocessing_result(
        source="landsat",
        file_name="TEST_FILE.TIF",
        statistics={
            "temperature_min_celsius": 12.0,
            "temperature_max_celsius": 36.0,
            "temperature_mean_celsius": 24.0,
            "temperature_median_celsius": 23.5,
            "temperature_std_celsius": 4.0,
            "valid_pixels": 1000,
            "nodata_pixels": 50,
            "valid_percentage": 95.0,
        },
        parameters={"scale_factor": 4, "unit": "celsius"},
        quality_flags={"fill_fraction": 0.05, "nodata_pixels": 50},
        notes="Uji unit test.",
    )
    assert path
    assert path.endswith(".md")
    p = Path(path)
    assert p.exists()
    content = p.read_text(encoding="utf-8")
    assert "Preprocessing" in content
    assert "TEST_FILE.TIF" in content
    assert "BAIK" in content
    assert "Rekomendasi" in content
    assert "12.00" in content
    assert "36.00" in content
    # Cleanup
    p.unlink()

def test_log_valid_percentage_as_number():
    """valid_percentage bisa berupa angka 0-100 atau 0-1."""
    path = log_preprocessing_result(
        source="era5",
        file_name="TEST_ERA5.nc",
        statistics={
            "min": 5.0, "max": 35.0, "mean": 20.0,
            "std": 3.0, "median": 19.5,
            "valid_percentage": 90.0,
        },
    )
    assert path
    content = Path(path).read_text(encoding="utf-8")
    assert "90.00%" in content
    Path(path).unlink()

def test_log_from_eda_results_skips_failure():
    """Bila EDA gagal, tidak ada catatan yang dibuat."""
    results = {"status": "ERROR", "error": "test error"}
    path = log_from_eda_results(results, source="landsat")
    assert path == ""

def test_log_from_eda_results_success():
    """Bila EDA sukses, catatan dibuat."""
    results = {
        "status": "SUCCESS",
        "statistics": {
            "temperature_min_celsius": 10.0,
            "temperature_max_celsius": 40.0,
            "temperature_mean_celsius": 25.0,
            "temperature_median_celsius": 24.0,
            "temperature_std_celsius": 5.0,
            "valid_pixels": 5000,
            "nodata_pixels": 100,
            "valid_percentage": 98.0,
        },
        "metadata_path": "metadata.json",
        "config": {"scale_factor": 4, "status": "PROTOTYPE_ONLY"},
    }
    path = log_from_eda_results(results, source="landsat",
                                file_name="TEST.TIF")
    assert path
    p = Path(path)
    assert p.exists()
    content = p.read_text(encoding="utf-8")
    assert "TEST.TIF" in content
    assert "BAIK" in content
    assert "98.00%" in content
    p.unlink()
