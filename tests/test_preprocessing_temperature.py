"""Test untuk preprocessing: konversi suhu Landsat dan ERA5."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.preprocessing import (
    ERA5_KELVIN_OFFSET,
    LANDSAT_ST_OFFSET,
    LANDSAT_ST_SCALE,
    era5_kelvin_to_celsius,
    landsat_dn_to_celsius,
    load_era5_temperature,
    load_landsat_st,
    normalize_image,
)


# --------------------------------------------------------------------------- #
#  Test: landsat_dn_to_celsius
# --------------------------------------------------------------------------- #

class TestLandsatDnToCelsius:
    def test_basic_conversion(self):
        """DN=44947 -> 302.6K -> 29.45C (contoh USGS)."""
        dn = np.array([44947], dtype=np.uint16)
        celsius = landsat_dn_to_celsius(dn)
        expected = 44947 * 0.00341802 + 149.0 - 273.15
        assert abs(celsius[0] - expected) < 0.01

    def test_zero_dn(self):
        """DN=0 -> 149K -> -124.15C (NoData, akan di-mask nanti)."""
        dn = np.array([0], dtype=np.uint16)
        celsius = landsat_dn_to_celsius(dn)
        expected = 0 * 0.00341802 + 149.0 - 273.15
        assert abs(celsius[0] - expected) < 0.01

    def test_max_dn(self):
        """DN=65535 -> suhu maksimum."""
        dn = np.array([65535], dtype=np.uint16)
        celsius = landsat_dn_to_celsius(dn)
        expected = 65535 * 0.00341802 + 149.0 - 273.15
        assert abs(celsius[0] - expected) < 0.01

    def test_realistic_range(self):
        """Suhu surface temperature Pulau Jawa: 10-80C."""
        dn = np.array([40511, 47442, 60091], dtype=np.uint16)
        celsius = landsat_dn_to_celsius(dn)
        # 40511 -> 14.32C, 47442 -> 38.01C, 60091 -> 81.24C
        assert celsius[0] > 10  # ~14C
        assert celsius[1] > 30  # ~38C
        assert celsius[2] > 80  # ~81C

    def test_output_dtype(self):
        """Output harus float32."""
        dn = np.array([44947], dtype=np.uint16)
        celsius = landsat_dn_to_celsius(dn)
        assert celsius.dtype == np.float32


# --------------------------------------------------------------------------- #
#  Test: era5_kelvin_to_celsius
# --------------------------------------------------------------------------- #

class TestEra5KelvinToCelsius:
    def test_basic_conversion(self):
        """300K = 26.85C."""
        kelvin = np.array([300.0])
        celsius = era5_kelvin_to_celsius(kelvin)
        assert abs(celsius[0] - 26.85) < 0.01

    def test_zero_kelvin(self):
        """0K = -273.15C."""
        kelvin = np.array([0.0])
        celsius = era5_kelvin_to_celsius(kelvin)
        assert abs(celsius[0] - (-273.15)) < 0.01

    def test_realistic_range(self):
        """ERA5 suhu Jawa: 286-300K (13-27C)."""
        kelvin = np.array([286.44, 295.15, 300.07])
        celsius = era5_kelvin_to_celsius(kelvin)
        assert celsius[0] > 12  # ~13.29C
        assert celsius[1] > 20  # ~22C
        assert celsius[2] > 25  # ~26.92C


# --------------------------------------------------------------------------- #
#  Test: load_landsat_st (dengan data nyata)
# --------------------------------------------------------------------------- #

class TestLoadLandsatSt:
    @pytest.fixture
    def landsat_file(self):
        """Cari file Landsat yang ada."""
        ls_dir = Path(__file__).resolve().parents[1] / "dataset" / "raw" / "landsat_java"
        files = list(ls_dir.glob("*_ST_B10.tif"))
        if not files:
            pytest.skip("Tidak ada file Landsat Java")
        return str(files[0])

    def test_load_returns_celsius(self, landsat_file):
        """Load Landsat ST_B10 dan konversi ke Celsius."""
        temp = load_landsat_st(landsat_file)
        assert temp.dtype == np.float32

        # Cek suhu valid (bukan 0 = NoData)
        valid = temp[temp > 0]
        if len(valid) > 0:
            # Surface temperature Jawa: 5-90C
            assert valid.min() > -5
            assert valid.max() < 100

    def test_nodata_is_zero(self, landsat_file):
        """Pixel DN=0 (NoData) harus tetap 0.0."""
        temp = load_landsat_st(landsat_file)
        # Harus ada pixel 0 (karena clip ke AOI penuh)
        assert np.any(temp == 0)


# --------------------------------------------------------------------------- #
#  Test: load_era5_temperature (dengan data nyata)
# --------------------------------------------------------------------------- #

class TestLoadEra5Temperature:
    @pytest.fixture
    def era5_file(self):
        """Cari file ERA5 yang ada."""
        era5_dir = Path(__file__).resolve().parents[1] / "dataset" / "raw" / "era5_java"
        files = list(era5_dir.glob("*_era5_lst.tif"))
        if not files:
            pytest.skip("Tidak ada file ERA5 Java")
        return str(files[0])

    def test_load_returns_celsius(self, era5_file):
        """Load ERA5 temperature dan konversi ke Celsius."""
        temp = load_era5_temperature(era5_file)
        assert temp.dtype == np.float32

        valid = temp[temp > 0]
        if len(valid) > 0:
            # Air temperature Jawa: 10-35C
            assert valid.min() > 5
            assert valid.max() < 40


# --------------------------------------------------------------------------- #
#  Test: konstanta
# --------------------------------------------------------------------------- #

class TestConstants:
    def test_landsat_scale(self):
        """Scale factor USGS resmi."""
        assert LANDSAT_ST_SCALE == 0.00341802

    def test_landsat_offset(self):
        """Offset USGS resmi (149.0, bukan 1490.0)."""
        assert LANDSAT_ST_OFFSET == 149.0

    def test_era5_offset(self):
        """Kelvin ke Celsius offset."""
        assert ERA5_KELVIN_OFFSET == 273.15
