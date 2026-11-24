"""PyTorch Dataset untuk data Pulau Jawa — Landsat ST_B10 + ERA5.

Mengimplementasikan DEC-010 (split per tahun), DEC-011 (reduced-resolution),
DEC-006 (ERA5 auxiliary), DEC-018 (data Pulau Jawa).
"""
import os
import re
import glob
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from skimage.transform import resize

from src.data.preprocessing import load_landsat_st, load_era5_temperature


# --------------------------------------------------------------------------- #
#  Util: parse tanggal dari nama file
# --------------------------------------------------------------------------- #

_LANDSAT_DATE_RE = re.compile(r"LC(\d)(\d{3})(\d{3})(\d{7})LGN00", re.IGNORECASE)
_ERA5_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def parse_landsat_date(filename: str) -> Optional[datetime]:
    """Parse tanggal akuisisi dari nama file Landsat.

    Format: LC91160662024106LGN00_ST_B10.tif
    Pattern: LC + sat(1) + path(3) + row(3) + YYYYDOY(7) + LGN00

    Returns:
        datetime or None if not parseable
    """
    m = _LANDSAT_DATE_RE.search(filename)
    if not m:
        return None
    # group(4) = YYYYDOY (7 digit)
    doy_str = m.group(4)
    if len(doy_str) != 7:
        return None
    year = int(doy_str[:4])
    doy = int(doy_str[4:7])
    try:
        return datetime(year, 1, 1) + timedelta(days=doy - 1)
    except ValueError:
        return None


def parse_era5_date(filename: str) -> Optional[datetime]:
    """Parse tanggal dari nama file ERA5.

    Format: 2023-09-09_era5_lst.tif
    """
    m = _ERA5_DATE_RE.search(filename)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d")
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
#  Util: cari pasangan Landsat-ERA5 terdekat
# --------------------------------------------------------------------------- #

def find_nearest_era5(
    landsat_date: datetime,
    era5_files: list[str],
    max_days_diff: int = 30,
) -> Optional[str]:
    """Cari file ERA5 dengan tanggal terdekat dengan Landsat.

    Args:
        landsat_date: Tanggal akuisisi Landsat
        era5_files: List path file ERA5
        max_days_diff: Selisih hari maksimum (default 30)

    Returns:
        Path ke file ERA5 terdekat, atau None jika tidak ada dalam threshold
    """
    best_file = None
    best_diff = max_days_diff + 1

    for f in era5_files:
        era5_date = parse_era5_date(os.path.basename(f))
        if era5_date is None:
            continue
        diff = abs((era5_date - landsat_date).days)
        if diff < best_diff:
            best_diff = diff
            best_file = f

    return best_file if best_diff <= max_days_diff else None


# --------------------------------------------------------------------------- #
#  Dataset
# --------------------------------------------------------------------------- #

class JavaThermalSRDataset(Dataset):
    """Dataset untuk super-resolution citra termal Pulau Jawa.

    Load Landsat 9 ST_B10 sebagai HR target, generate LR via bicubic
    downsampling faktor 4, dan opsional load ERA5 sebagai auxiliary input.

    Split per tahun (DEC-010):
        - train: 2022, 2023
        - val: 2024
        - test: 2025

    Args:
        landsat_dir: Directory berisi Landsat ST_B10 .tif
        era5_dir: Directory berisi ERA5 .tif
        split: "train", "val", or "test"
        train_years: List tahun untuk training (default [2022, 2023])
        val_years: List tahun untuk validation (default [2024])
        test_years: List tahun untuk testing (default [2025])
        upscale_factor: Factor for LR generation (default 4, DEC-007)
        patch_size_hr: HR patch size (default 96)
        use_era5: Load ERA5 as auxiliary input (default True, DEC-006)
        max_temp_c: Clip temperature to [0, max_temp_c] (default 90.0)
        max_era5_diff_days: Max days between Landsat and ERA5 (default 30)
    """

    def __init__(
        self,
        landsat_dir: str,
        era5_dir: str,
        split: str = "train",
        train_years: list[int] | None = None,
        val_years: list[int] | None = None,
        test_years: list[int] | None = None,
        upscale_factor: int = 4,
        patch_size_hr: int = 96,
        use_era5: bool = True,
        max_temp_c: float = 90.0,
        max_era5_diff_days: int = 30,
    ):
        self.upscale_factor = upscale_factor
        self.patch_size_hr = patch_size_hr
        self.patch_size_lr = patch_size_hr // upscale_factor
        self.use_era5 = use_era5
        self.max_temp_c = max_temp_c

        train_years = train_years or [2022, 2023]
        val_years = val_years or [2024]
        test_years = test_years or [2025]

        if split == "train":
            years = train_years
        elif split == "val":
            years = val_years
        elif split == "test":
            years = test_years
        else:
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")

        # List semua file Landsat
        all_landsat = sorted(glob.glob(os.path.join(landsat_dir, "*_ST_B10.tif")))
        all_era5 = sorted(glob.glob(os.path.join(era5_dir, "*_era5_lst.tif")))

        # Filter by year
        self.samples: list[dict] = []
        for ls_file in all_landsat:
            ls_date = parse_landsat_date(os.path.basename(ls_file))
            if ls_date is None:
                continue
            if ls_date.year not in years:
                continue

            # Cari ERA5 terdekat
            era5_file = None
            if use_era5:
                era5_file = find_nearest_era5(ls_date, all_era5, max_era5_diff_days)

            self.samples.append({
                "landsat": ls_file,
                "era5": era5_file,
                "date": ls_date,
            })

        # Precompute patches per scene
        self.patches: list[dict] = []
        for sample in self.samples:
            patches_per_scene = self._count_patches_in_scene(sample["landsat"])
            for i in range(patches_per_scene):
                self.patches.append({
                    "landsat": sample["landsat"],
                    "era5": sample["era5"],
                    "patch_idx": i,
                    "patches_per_scene": patches_per_scene,
                    "date": sample["date"],
                })

    def _count_patches_in_scene(self, landsat_file: str) -> int:
        """Estimasi jumlah patch per scene berdasarkan dimensi."""
        with rasterio.open(landsat_file) as src:
            h, w = src.height, src.width
        # Grid patch non-overlapping
        n_h = max(1, h // self.patch_size_hr)
        n_w = max(1, w // self.patch_size_hr)
        return n_h * n_w

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = self.patches[idx]

        # Load Landsat HR (NoData=0.0, bukan NaN)
        hr = load_landsat_st(patch["landsat"])
        hr = np.clip(hr, 0, self.max_temp_c)

        # Generate LR via bicubic downsampling
        h, w = hr.shape
        lr_h, lr_w = max(1, h // self.upscale_factor), max(1, w // self.upscale_factor)
        lr = resize(hr, (lr_h, lr_w), order=3, anti_aliasing=True, preserve_range=True)

        # Crop patch
        hr_patch, lr_patch = self._crop_patch(hr, lr, patch["patch_idx"], patch["patches_per_scene"])

        # Add channel dimension: (1, H, W)
        hr_t = torch.from_numpy(hr_patch[np.newaxis, ...].astype(np.float32))
        lr_t = torch.from_numpy(lr_patch[np.newaxis, ...].astype(np.float32))

        result = {"lr": lr_t, "hr": hr_t}

        # Load ERA5 auxiliary if available
        if self.use_era5 and patch["era5"] is not None:
            era5 = load_era5_temperature(patch["era5"])
            era5 = np.clip(era5, 0, self.max_temp_c)
            # Resize ERA5 to match HR spatial dims
            era5_resized = resize(era5, (hr.shape[0], hr.shape[1]),
                                  order=1, anti_aliasing=True, preserve_range=True)
            # Crop patch
            era5_patch, _ = self._crop_patch(era5_resized, None, patch["patch_idx"],
                                             patch["patches_per_scene"])
            result["era5"] = torch.from_numpy(era5_patch[np.newaxis, ...].astype(np.float32))

        return result

    def _crop_patch(self, hr: np.ndarray, lr: np.ndarray | None,
                    patch_idx: int, patches_per_scene: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Crop non-overlapping patch from HR and LR."""
        h, w = hr.shape
        n_h = max(1, h // self.patch_size_hr)
        n_w = max(1, w // self.patch_size_hr)

        row = patch_idx // n_w
        col = patch_idx % n_w

        hr_y0 = row * self.patch_size_hr
        hr_x0 = col * self.patch_size_hr
        hr_patch = hr[hr_y0:hr_y0 + self.patch_size_hr, hr_x0:hr_x0 + self.patch_size_hr]

        lr_patch = None
        if lr is not None:
            lr_y0 = row * self.patch_size_lr
            lr_x0 = col * self.patch_size_lr
            lr_patch = lr[lr_y0:lr_y0 + self.patch_size_lr, lr_x0:lr_x0 + self.patch_size_lr]

        return hr_patch, lr_patch


# --------------------------------------------------------------------------- #
#  Helper: get scene-level info
# --------------------------------------------------------------------------- #

def get_scene_info(landsat_dir: str, era5_dir: str) -> dict:
    """Get summary info tentang data Pulau Jawa.

    Returns:
        dict dengan: total_landsat, total_era5, dates, coverage_years
    """
    landsat_files = sorted(glob.glob(os.path.join(landsat_dir, "*_ST_B10.tif")))
    era5_files = sorted(glob.glob(os.path.join(era5_dir, "*_era5_lst.tif")))

    ls_dates = []
    for f in landsat_files:
        d = parse_landsat_date(os.path.basename(f))
        if d:
            ls_dates.append(d)

    era5_dates = []
    for f in era5_files:
        d = parse_era5_date(os.path.basename(f))
        if d:
            era5_dates.append(d)

    ls_years = sorted(set(d.year for d in ls_dates))
    era5_years = sorted(set(d.year for d in era5_dates))

    return {
        "total_landsat": len(landsat_files),
        "total_era5": len(era5_files),
        "landsat_dates": [d.strftime("%Y-%m-%d") for d in ls_dates],
        "era5_dates": [d.strftime("%Y-%m-%d") for d in era5_dates],
        "landsat_years": ls_years,
        "era5_years": era5_years,
        "landsat_year_counts": {y: ls_dates.count(y) for y in ls_years} if hasattr(ls_dates, 'count') else {},
    }
