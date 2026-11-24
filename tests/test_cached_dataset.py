"""Test untuk CachedThermalSRDataset."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.cached_dataset import CachedThermalSRDataset


# --------------------------------------------------------------------------- #
#  Fixtures: create mock patch data
# --------------------------------------------------------------------------- #

@pytest.fixture
def mock_patch_data(tmp_path):
    """Create mock patch .npy files in tmp_path.

    Structure:
        tmp_path/
            train/
                hr/  patch_000.npy (96x96)
                lr/  patch_000.npy (24x24)
                era5/patch_000.npy (96x96)
            val/
                hr/  patch_100.npy
                lr/  patch_100.npy
                era5/patch_100.npy
    """
    for split in ["train", "val"]:
        for subdir in ["hr", "lr", "era5"]:
            (tmp_path / split / subdir).mkdir(parents=True, exist_ok=True)

    for split, start in [("train", 0), ("val", 100)]:
        for i in range(5):
            name = f"patch_{start + i:04d}"

            # HR: 96x96, temperature 20-40 Celsius
            hr = np.random.uniform(20, 40, (96, 96)).astype(np.float32)
            np.save(tmp_path / split / "hr" / f"{name}.npy", hr)

            # LR: 24x24
            lr = np.random.uniform(20, 40, (24, 24)).astype(np.float32)
            np.save(tmp_path / split / "lr" / f"{name}.npy", lr)

            # ERA5: 96x96
            era5 = np.random.uniform(15, 30, (96, 96)).astype(np.float32)
            np.save(tmp_path / split / "era5" / f"{name}.npy", era5)

    return tmp_path


# --------------------------------------------------------------------------- #
#  Tests
# --------------------------------------------------------------------------- #

class TestCachedThermalSRDataset:
    def test_loads_train_split(self, mock_patch_data):
        """Dataset harus load 5 patches dari train split."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
            use_era5=True,
        )
        assert len(ds) == 5

    def test_loads_val_split(self, mock_patch_data):
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="val",
            use_era5=True,
        )
        assert len(ds) == 5

    def test_getitem_returns_dict(self, mock_patch_data):
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
        )
        item = ds[0]
        assert "lr" in item
        assert "hr" in item
        assert isinstance(item["lr"], torch.Tensor)
        assert isinstance(item["hr"], torch.Tensor)

    def test_hr_shape(self, mock_patch_data):
        """HR harus 96x96."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
        )
        item = ds[0]
        assert item["hr"].shape == (1, 96, 96)

    def test_lr_shape(self, mock_patch_data):
        """LR harus 24x24."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
        )
        item = ds[0]
        assert item["lr"].shape == (1, 24, 24)

    def test_era5_shape(self, mock_patch_data):
        """ERA5 harus 96x96."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
            use_era5=True,
        )
        item = ds[0]
        assert "era5" in item
        assert item["era5"].shape == (1, 96, 96)

    def test_no_era5_when_disabled(self, mock_patch_data):
        """Jika use_era5=False, era5 tidak ada."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
            use_era5=False,
        )
        item = ds[0]
        assert "era5" not in item

    def test_normalize_range(self, mock_patch_data):
        """Jika normalize=True, values harus [0, 1]."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
            normalize=True,
            temp_min=-10.0,
            temp_max=90.0,
        )
        item = ds[0]
        assert item["hr"].min() >= 0.0
        assert item["hr"].max() <= 1.0
        assert item["lr"].min() >= 0.0
        assert item["lr"].max() <= 1.0

    def test_no_normalize(self, mock_patch_data):
        """Jika normalize=False, values harus dalam Celsius."""
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
            normalize=False,
        )
        item = ds[0]
        # Mock data: 20-40 Celsius
        assert item["hr"].min() >= 20.0 - 1.0  # allow clip margin
        assert item["hr"].max() <= 40.0 + 1.0

    def test_get_patch_names(self, mock_patch_data):
        ds = CachedThermalSRDataset(
            root_dir=str(mock_patch_data),
            split="train",
        )
        names = ds.get_patch_names()
        assert len(names) == 5
        assert all(n.startswith("patch_") for n in names)

    def test_missing_dir_raises(self, tmp_path):
        """Dataset dari direktori kosong harus return len=0."""
        ds = CachedThermalSRDataset(
            root_dir=str(tmp_path),
            split="train",
        )
        assert len(ds) == 0

    def test_missing_era5_files(self, tmp_path):
        """Jika era5 dir ada tapi file tidak ada, era5 tidak di-load."""
        for subdir in ["hr", "lr"]:
            (tmp_path / "train" / subdir).mkdir(parents=True, exist_ok=True)

        hr = np.random.uniform(20, 40, (96, 96)).astype(np.float32)
        lr = np.random.uniform(20, 40, (24, 24)).astype(np.float32)
        np.save(tmp_path / "train" / "hr" / "test.npy", hr)
        np.save(tmp_path / "train" / "lr" / "test.npy", lr)

        ds = CachedThermalSRDataset(
            root_dir=str(tmp_path),
            split="train",
            use_era5=True,
        )
        item = ds[0]
        assert "era5" not in item  # era5 dir doesn't exist
