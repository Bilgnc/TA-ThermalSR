"""Test untuk JavaThermalSRDataset dan helper functions."""
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.java_dataset import (
    JavaThermalSRDataset,
    find_nearest_era5,
    get_scene_info,
    parse_era5_date,
    parse_landsat_date,
)


# --------------------------------------------------------------------------- #
#  Test: parse_landsat_date
# --------------------------------------------------------------------------- #

class TestParseLandsatDate:
    def test_valid_filename(self):
        """LC91190652023252LGN00 -> 2023-09-09 (day 252 of 2023)."""
        d = parse_landsat_date("LC91190652023252LGN00_ST_B10.tif")
        assert d is not None
        assert d.year == 2023
        assert d.month == 9
        assert d.day == 9  # day 252 = Sep 9, 2023

    def test_another_scene(self):
        """LC91160662024106LGN00 -> 2024-04-15 (day 106)."""
        d = parse_landsat_date("LC91160662024106LGN00_ST_B10.tif")
        assert d is not None
        assert d.year == 2024
        assert d.month == 4
        assert d.day == 15  # day 106 = Apr 15, 2024

    def test_invalid_filename(self):
        assert parse_landsat_date("invalid.tif") is None

    def test_empty_string(self):
        assert parse_landsat_date("") is None


# --------------------------------------------------------------------------- #
#  Test: parse_era5_date
# --------------------------------------------------------------------------- #

class TestParseEra5Date:
    def test_valid_filename(self):
        d = parse_era5_date("2023-09-09_era5_lst.tif")
        assert d is not None
        assert d.year == 2023
        assert d.month == 9
        assert d.day == 9

    def test_invalid_filename(self):
        assert parse_era5_date("invalid.tif") is None

    def test_empty_string(self):
        assert parse_era5_date("") is None


# --------------------------------------------------------------------------- #
#  Test: find_nearest_era5
# --------------------------------------------------------------------------- #

class TestFindNearestEra5:
    def test_exact_match(self):
        """ERA5 dengan tanggal sama -> should return that file."""
        ls_date = datetime(2023, 9, 9)
        era5_files = ["dir/2023-09-09_era5_lst.tif"]
        result = find_nearest_era5(ls_date, era5_files)
        assert result == "dir/2023-09-09_era5_lst.tif"

    def test_nearest_within_threshold(self):
        ls_date = datetime(2023, 9, 10)
        era5_files = ["dir/2023-09-09_era5_lst.tif", "dir/2023-09-15_era5_lst.tif"]
        result = find_nearest_era5(ls_date, era5_files)
        assert "2023-09-09" in result

    def test_too_far(self):
        ls_date = datetime(2023, 9, 9)
        era5_files = ["dir/2023-10-20_era5_lst.tif"]  # 41 days diff
        result = find_nearest_era5(ls_date, era5_files, max_days_diff=30)
        assert result is None

    def test_empty_list(self):
        result = find_nearest_era5(datetime(2023, 9, 9), [])
        assert result is None


# --------------------------------------------------------------------------- #
#  Test: JavaThermalSRDataset (dengan data nyata)
# --------------------------------------------------------------------------- #

@pytest.fixture
def small_scene(tmp_path):
    """Scene sintetis 384x384 (DN uint16) agar tes tidak mengalokasikan 3,7 GiB."""
    import rasterio
    from rasterio.transform import from_origin

    ls = tmp_path / "landsat"
    ls.mkdir()
    # DN yang memetakan ke sekitar 10-45 C: DN = (C + 124,15) / 0,00341802
    dn = np.linspace(39300, 49500, 384 * 384, dtype=np.float32).reshape(384, 384).astype("uint16")
    profil = dict(driver="GTiff", height=384, width=384, count=1, dtype="uint16",
                  crs="EPSG:4326", transform=from_origin(106.0, -6.0, 0.0001, 0.0001), nodata=0)
    with rasterio.open(ls / "LC91190652023252LGN00_ST_B10.tif", "w", **profil) as dst:
        dst.write(dn, 1)

    era5 = tmp_path / "era5"
    era5.mkdir()
    return str(ls), str(era5)


class TestJavaThermalSRDataset:
    @pytest.fixture
    def data_dirs(self):
        """Cek apakah data Pulau Jawa tersedia."""
        base = Path(__file__).resolve().parents[1]
        ls_dir = base / "dataset" / "raw" / "landsat_java"
        era5_dir = base / "dataset" / "raw" / "era5_java"
        if not ls_dir.exists() or not era5_dir.exists():
            pytest.skip("Data Pulau Jawa belum tersedia")
        return str(ls_dir), str(era5_dir)

    def test_dataset_loads(self, data_dirs):
        """Dataset harus bisa di-instantiate."""
        ls_dir, era5_dir = data_dirs
        ds = JavaThermalSRDataset(
            landsat_dir=ls_dir,
            era5_dir=era5_dir,
            split="train",
            train_years=[2023, 2024],  # use available years
            val_years=[2024],
            test_years=[2025],
        )
        assert len(ds) > 0

    def test_getitem_returns_dict(self, small_scene):
        """__getitem__ harus return dict dengan 'lr' dan 'hr' keys."""
        ls_dir, era5_dir = small_scene
        ds = JavaThermalSRDataset(
            landsat_dir=ls_dir,
            era5_dir=era5_dir,
            split="train",
            train_years=[2023, 2024],
        )
        item = ds[0]
        assert "lr" in item
        assert "hr" in item
        assert isinstance(item["lr"], torch.Tensor)
        assert isinstance(item["hr"], torch.Tensor)

    def test_lr_hr_shapes(self, small_scene):
        """LR harus 1/4 ukuran HR (factor 4)."""
        ls_dir, era5_dir = small_scene
        ds = JavaThermalSRDataset(
            landsat_dir=ls_dir,
            era5_dir=era5_dir,
            split="train",
            train_years=[2023, 2024],
            upscale_factor=4,
            patch_size_hr=96,
        )
        item = ds[0]
        assert item["hr"].shape[-1] == 96  # HR patch 96x96
        assert item["lr"].shape[-1] == 24  # LR patch 24x24

    def test_temperature_range(self, small_scene):
        """Suhu harus dalam range 0-90 Celsius."""
        ls_dir, era5_dir = small_scene
        ds = JavaThermalSRDataset(
            landsat_dir=ls_dir,
            era5_dir=era5_dir,
            split="train",
            train_years=[2023, 2024],
            max_temp_c=90.0,
        )
        item = ds[0]
        assert item["hr"].min() >= 0.0
        assert item["hr"].max() <= 90.0
        assert item["lr"].min() >= 0.0
        assert item["lr"].max() <= 90.0

    def test_era5_auxiliary(self, small_scene):
        """Jika use_era5=True, item harus punya 'era5' key."""
        ls_dir, era5_dir = small_scene
        ds = JavaThermalSRDataset(
            landsat_dir=ls_dir,
            era5_dir=era5_dir,
            split="train",
            train_years=[2023, 2024],
            use_era5=True,
        )
        item = ds[0]
        if item.get("era5") is not None:
            assert isinstance(item["era5"], torch.Tensor)
            assert item["era5"].shape[-1] == 96

    def test_invalid_split_raises(self, data_dirs):
        """Split invalid harus raise ValueError."""
        ls_dir, era5_dir = data_dirs
        with pytest.raises(ValueError):
            JavaThermalSRDataset(
                landsat_dir=ls_dir,
                era5_dir=era5_dir,
                split="invalid",
            )

    def test_year_filter(self, data_dirs):
        """Hanya file tahun yang ditentukan yang masuk."""
        ls_dir, era5_dir = data_dirs
        ds = JavaThermalSRDataset(
            landsat_dir=ls_dir,
            era5_dir=era5_dir,
            split="train",
            train_years=[2022],  # Only 2022
        )
        # All 2023/2024 scenes should be excluded
        for patch in ds.patches:
            assert patch["date"].year == 2022


# --------------------------------------------------------------------------- #
#  Test: get_scene_info
# --------------------------------------------------------------------------- #

class TestGetSceneInfo:
    def test_returns_info(self):
        """get_scene_info harus return dict dengan info lengkap."""
        base = Path(__file__).resolve().parents[1]
        ls_dir = base / "dataset" / "raw" / "landsat_java"
        era5_dir = base / "dataset" / "raw" / "era5_java"
        if not ls_dir.exists():
            pytest.skip("Data Pulau Jawa belum tersedia")

        info = get_scene_info(str(ls_dir), str(era5_dir))
        assert info["total_landsat"] > 0
        assert info["total_era5"] > 0
        assert len(info["landsat_dates"]) > 0
        assert len(info["era5_dates"]) > 0
