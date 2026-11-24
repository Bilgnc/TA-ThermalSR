"""Preprocess data Pulau Jawa: ekstrak patch valid dari GeoTIFF ke .npy.

Pipeline:
1. Load setiap scene Landsat ST_B10 (convert ke Celsius)
2. Cari region dengan valid pixels (>threshold)
3. Ekstrak patch 96x96 HR + 24x24 LR (bicubic downsample)
4. Match ERA5 auxiliary untuk setiap patch
5. Simpan sebagai .npy di dataset/processed/patches/

Output structure:
    dataset/processed/patches/
        train/
            hr/   *.npy  (96x96 float32)
            lr/   *.npy  (24x24 float32)
            era5/ *.npy  (96x96 float32, optional)
        val/
            ...
        test/
            ...
"""
import os
import sys
import glob
import json
import time
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import rasterio
from skimage.transform import resize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml

from src.data.cloud_masking import (CloudMaskConfig, patch_valid_counts,
                                    reject_low_valid_patches,
                                    select_patch_origins, summarize_mask)
from src.data.preprocessing import (load_landsat_st_masked, load_era5_temperature,
                                    make_lr)
from src.data.java_dataset import parse_landsat_date, parse_era5_date, find_nearest_era5


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #

LANDSAT_DIR = "dataset/raw/landsat_java"
ERA5_DIR = "dataset/raw/era5_java"
# Protokol degradasi LR (bicubic = kanonik sejak 2026-10-28; subsample = protokol
# lama dataset 2026-10-23 yang masih bisa direproduksi). Bisa dioverride lewat env
# supaya server bisa membangun dataset baru TANPA menimpa yang lama:
#   TA_LR_MODE=subsample  TA_OUTPUT_DIR=dataset/processed/patches_lama #   .venv/bin/python backend/scripts/preprocess_java_patches.py
LR_MODE = os.environ.get("TA_LR_MODE", "bicubic").strip().lower()
OUTPUT_DIR = os.environ.get("TA_OUTPUT_DIR", "dataset/processed/patches")
MAX_SCENES = int(os.environ.get("TA_MAX_SCENES", "0") or 0)   # 0 = semua scene
# Proses SATU scene saja (dipakai driver per-scene supaya satu scene gagal tidak
# membunuh seluruh rebuild, dan agar bisa melanjutkan yang belum selesai).
ONLY_SCENE = os.environ.get("TA_ONLY_SCENE", "").strip()

PATCH_SIZE_HR = 96
UPSCALE_FACTOR = 4
PATCH_SIZE_LR = PATCH_SIZE_HR // UPSCALE_FACTOR  # 24

# Minimum valid pixel fraction in a patch (otherwise discard)
MIN_VALID_FRAC = 0.80

# Temperature range (Celsius) — clip outliers
TEMP_MIN = -10.0
TEMP_MAX = 90.0

# Split config
TRAIN_YEARS = [2023]
VAL_YEARS = [2024]
TEST_YEARS = [2024]  # spatial holdout will be applied later

# ERA5 max temporal diff (days)
MAX_ERA5_DIFF = 30

# Cloud masking (QA_PIXEL) — dibaca dari configs/exp_001.yaml
CLOUD_CONFIG_PATH = "configs/exp_001.yaml"
CLOUD_REPORT_DIR = "dataset/metadata/cloud_reports"
CLOUD_QC_DIR = "outputs/cloud_qc"


def load_cloud_mask_config(path: str = CLOUD_CONFIG_PATH) -> CloudMaskConfig:
    """Delegasi ke satu implementasi di `src.data.cloud_masking` (Langkah 2)."""
    from src.data.cloud_masking import load_cloud_mask_config as _muat
    return _muat(path)


# --------------------------------------------------------------------------- #
#  Functions
# --------------------------------------------------------------------------- #

def extract_patches_from_scene(
    landsat_file: str,
    era5_file: str | None,
    split: str,
    scene_idx: int,
    output_dir: str,
    mask_cfg: CloudMaskConfig | None = None,
) -> dict:
    """Ekstrak patch valid dari satu scene Landsat.

    Optimasi:
    - Integral image untuk cek validitas O(1) per patch
    - ERA5 di-resize per-patch, bukan seluruh scene (hemat memori)

    Returns:
        dict dengan statistik: n_patches, n_valid, n_skipped
    """
    stats = {"n_patches": 0, "n_valid": 0, "n_skipped": 0}
    mask_cfg = mask_cfg or load_cloud_mask_config()

    # Load Landsat HR + cloud mask QA_PIXEL (piksel tidak valid = NaN)
    hr, valid_mask, mask_info = load_landsat_st_masked(landsat_file, config=mask_cfg)
    h, w = hr.shape
    n_flagged = mask_info["flags"]

    # Load ERA5 (dimensi asli, resize per-patch nanti)
    era5_raw = None
    era5_h, era5_w = 0, 0
    if era5_file:
        era5_raw = load_era5_temperature(era5_file)
        era5_h, era5_w = era5_raw.shape

    # Mask valid berasal dari QA_PIXEL (+validitas DN). JANGAN diganti nol:
    # piksel tidak valid tetap NaN dan mask disimpan per patch.
    hr_filled = np.clip(hr, TEMP_MIN, TEMP_MAX)
    vm_bool = np.asarray(valid_mask, dtype=bool)

    # LR dihitung PER PATCH (bukan per scene) memakai protokol kanonik:
    # bicubic order=3 + anti_alias (make_lr di src/data/preprocessing.py).
    # Sebelum 2026-10-28 di sini dipakai subsampling hr[::4,::4] sementara
    # dokumen menyebut "bicubic downsample" -> klaim metodologi tidak cocok
    # dengan data. Lihat docs/dataset_rebuild_bicubic.md.

    # Grid patch
    n_h = h // PATCH_SIZE_HR
    n_w = w // PATCH_SIZE_HR

    # Output dirs — create once at start
    hr_dir = os.path.join(output_dir, split, "hr")
    lr_dir = os.path.join(output_dir, split, "lr")
    era5_dir_out = os.path.join(output_dir, split, "era5")
    mask_dir = os.path.join(output_dir, split, "mask")
    os.makedirs(hr_dir, exist_ok=True)
    os.makedirs(lr_dir, exist_ok=True)
    os.makedirs(era5_dir_out, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)          # mask valid per patch (QA_PIXEL)

    scene_name = Path(landsat_file).stem.replace("_ST_B10", "")

    # Jumlah piksel valid per patch — reshape + block sum.
    # (Versi lama memakai integral image float64 seukuran scene: 3,73 GiB untuk
    #  scene 13486x37108 dan bisa gagal ArrayMemoryError di mesin 8 GB.)
    valid_counts = patch_valid_counts(vm_bool, PATCH_SIZE_HR)

    min_frac = float(getattr(mask_cfg, "minimum_valid_fraction_per_patch",
                             MIN_VALID_FRAC))
    min_valid_count = min_frac * (PATCH_SIZE_HR * PATCH_SIZE_HR)

    # Scale factor: ERA5 -> Landsat spatial ratio
    era5_scale_y = era5_h / h if era5_h > 0 else 1.0
    era5_scale_x = era5_w / w if era5_w > 0 else 1.0

    for row in range(n_h):
        for col in range(n_w):
            stats["n_patches"] += 1

            # Cek validitas via integral image
            y0 = row * PATCH_SIZE_HR
            x0 = col * PATCH_SIZE_HR
            y1 = y0 + PATCH_SIZE_HR
            x1 = x0 + PATCH_SIZE_HR

            valid_count = int(valid_counts[row, col])

            if valid_count < min_valid_count:
                stats["n_skipped"] += 1
                continue

            # HR patch
            hr_patch = hr_filled[y0:y1, x0:x1]

            # LR patch
            # LR kanonik: bicubic 4x, piksel tidak valid diisi rata-rata valid
            # patch ini SEBELUM resize supaya nilai 0 tidak menyebar ke piksel sah.
            mask_patch_bool = vm_bool[y0:y1, x0:x1]
            lr_patch = make_lr(hr_patch, UPSCALE_FACTOR, mode=LR_MODE,
                               valid_mask=mask_patch_bool)

            # ERA5 patch: resize per-patch dari dimensi ERA5 asli
            era5_patch = None
            if era5_raw is not None:
                # Map HR coords -> ERA5 coords
                ey0 = int(y0 * era5_scale_y)
                ex0 = int(x0 * era5_scale_x)
                ey1 = int(y1 * era5_scale_y)
                ex1 = int(x1 * era5_scale_x)
                # Clamp to ERA5 bounds
                ey0 = max(0, min(ey0, era5_h - 1))
                ex0 = max(0, min(ex0, era5_w - 1))
                ey1 = max(ey0 + 1, min(ey1, era5_h))
                ex1 = max(ex0 + 1, min(ex1, era5_w))

                era5_sub = era5_raw[ey0:ey1, ex0:ex1]
                # ERA5 NoData=0 already (load_era5_temperature sets NaN to 0)
                if era5_sub.shape != (PATCH_SIZE_HR, PATCH_SIZE_HR):
                    era5_patch = resize(
                        era5_sub, (PATCH_SIZE_HR, PATCH_SIZE_HR),
                        order=1, anti_aliasing=True, preserve_range=True,
                    ).astype(np.float32)
                else:
                    era5_patch = era5_sub.astype(np.float32)

            # Save — piksel tidak valid tetap NaN di HR, dan mask disimpan
            # terpisah supaya training/evaluasi hanya memakai piksel valid.
            patch_id = f"{scene_name}_r{row:04d}c{col:04d}"
            np.save(os.path.join(hr_dir, f"{patch_id}.npy"), hr_patch.astype(np.float32))
            np.save(os.path.join(lr_dir, f"{patch_id}.npy"), lr_patch.astype(np.float32))
            np.save(os.path.join(mask_dir, f"{patch_id}.npy"),
                    vm_bool[y0:y1, x0:x1].astype(np.uint8))
            if era5_patch is not None:
                np.save(os.path.join(era5_dir_out, f"{patch_id}.npy"), era5_patch)

            stats["n_valid"] += 1
            if np.isnan(hr_patch).any():
                stats["n_valid_partial"] = stats.get("n_valid_partial", 0) + 1

    # Ringkasan mask scene ini (untuk laporan QC/audit)
    stats["mask_summary"] = summarize_mask(valid_mask, mask_info["flags"])
    stats["qa_available"] = bool(mask_info["qa_available"])
    stats["mask_source"] = mask_info["source"]
    stats["mask_notes"] = mask_info["notes"]
    stats["min_valid_fraction_used"] = float(min_frac)
    stats["temperature_stats_valid_only"] = mask_info["temperature_stats_valid_only"]
    return stats


def main():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("PREPROCESSING DATA PULAU JAWA")
    print("=" * 60)
    print(f"Patch HR: {PATCH_SIZE_HR}x{PATCH_SIZE_HR}")
    print(f"Patch LR: {PATCH_SIZE_LR}x{PATCH_SIZE_LR}")
    print(f"Min valid fraction: {MIN_VALID_FRAC}")
    print(f"Mode degradasi LR: {LR_MODE}")
    print(f"Output: {OUTPUT_DIR}")
    print()

    # List files
    landsat_files = sorted(glob.glob(os.path.join(LANDSAT_DIR, "*_ST_B10.tif")))
    if ONLY_SCENE:
        landsat_files = [f for f in landsat_files if ONLY_SCENE in os.path.basename(f)]
        print(f"[SCENE] hanya memproses: {ONLY_SCENE} ({len(landsat_files)} berkas)")
    if MAX_SCENES:
        landsat_files = landsat_files[:MAX_SCENES]
        print(f"[UJI] dibatasi {MAX_SCENES} scene lewat TA_MAX_SCENES")
    era5_files = sorted(glob.glob(os.path.join(ERA5_DIR, "*_era5_lst.tif")))

    print(f"Landsat scenes: {len(landsat_files)}")
    print(f"ERA5 scenes: {len(era5_files)}")
    print()

    mask_cfg = load_cloud_mask_config()
    print(f"Cloud mask: enabled={mask_cfg.enabled} source={mask_cfg.source} "
          f"bits={mask_cfg.active_bits} min_valid_frac={mask_cfg.minimum_valid_fraction_per_patch}")
    print(f"QA_PIXEL tersedia? {'cek per scene' if True else ''}")
    print()
    os.makedirs(CLOUD_REPORT_DIR, exist_ok=True)
    os.makedirs(CLOUD_QC_DIR, exist_ok=True)

    all_stats = []

    for i, ls_file in enumerate(landsat_files):
        ls_date = parse_landsat_date(os.path.basename(ls_file))
        if ls_date is None:
            print(f"[{i+1}/{len(landsat_files)}] SKIP (no date): {os.path.basename(ls_file)}")
            continue

        # Determine split
        if ls_date.year in TRAIN_YEARS:
            split = "train"
        elif ls_date.year in VAL_YEARS:
            split = "val"
        elif ls_date.year in TEST_YEARS:
            split = "test"
        else:
            print(f"[{i+1}/{len(landsat_files)}] SKIP (year {ls_date.year}): {os.path.basename(ls_file)}")
            continue

        # Find ERA5
        era5_file = find_nearest_era5(ls_date, era5_files, MAX_ERA5_DIFF)

        print(f"[{i+1}/{len(landsat_files)}] {os.path.basename(ls_file)}")
        print(f"  Date: {ls_date.strftime('%Y-%m-%d')} | Split: {split} | ERA5: {'yes' if era5_file else 'no'}")

        t0 = time.time()
        stats = extract_patches_from_scene(ls_file, era5_file, split, i, OUTPUT_DIR,
                                           mask_cfg=mask_cfg)
        elapsed = time.time() - t0

        # Laporan cloud mask per scene (audit) — file mentah tidak diubah
        report = {
            "scene_id": os.path.basename(ls_file).replace("_ST_B10.tif", ""),
            "scene_file": os.path.basename(ls_file),
            "date": ls_date.strftime("%Y-%m-%d"),
            "split": split,
            "scale_m": 30,
            "aoi": "Pulau Jawa (105.0–115.0 lon, -9.0–-5.4 lat)",
            "qa_rules": mask_cfg.to_dict(),
            "qa_available": stats.get("qa_available"),
            "mask_source": stats.get("mask_source"),
            "valid_fraction_scene": round(float(stats["mask_summary"]["valid_fraction"]), 6),
            "flag_counts": {k: v["count"] for k, v in stats["mask_summary"]["flags"].items()},
            "temperature_stats_valid_only": stats.get("temperature_stats_valid_only"),
            "patches_accepted": stats["n_valid"],
            "patches_skipped": stats["n_skipped"],
            "patches_with_partial_invalid": stats.get("n_valid_partial", 0),
            "notes": stats.get("mask_notes", []),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
        rep_path = os.path.join(CLOUD_REPORT_DIR, f"{report['scene_id']}_cloud_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"  Patches: {stats['n_valid']}/{stats['n_patches']} (skipped {stats['n_skipped']}) | {elapsed:.1f}s")

        stats["scene"] = os.path.basename(ls_file)
        stats["date"] = ls_date.strftime("%Y-%m-%d")
        stats["split"] = split
        stats["has_era5"] = era5_file is not None
        all_stats.append(stats)

    # Summary
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        split_stats = [s for s in all_stats if s["split"] == split]
        total_valid = sum(s["n_valid"] for s in split_stats)
        total_patches = sum(s["n_patches"] for s in split_stats)
        print(f"{split}: {total_valid} valid patches / {total_patches} total ({len(split_stats)} scenes)")

    # Save summary
    summary_path = os.path.join(OUTPUT_DIR, "preprocessing_summary.json")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump({
            "config": {
                "patch_size_hr": PATCH_SIZE_HR,
                "patch_size_lr": PATCH_SIZE_LR,
                "upscale_factor": UPSCALE_FACTOR,
                "lr_mode": LR_MODE,
                "min_valid_frac": MIN_VALID_FRAC,
                "temp_min": TEMP_MIN,
                "temp_max": TEMP_MAX,
                "train_years": TRAIN_YEARS,
                "val_years": VAL_YEARS,
                "test_years": TEST_YEARS,
            },
            "scenes": all_stats,
            "total_valid_patches": sum(s["n_valid"] for s in all_stats),
        }, f, indent=2)
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
