"""Download data Pulau Jawa dari Google Earth Engine.

Download:
    1. Landsat 9 L2 Thermal (ST_B10) — 20 scene terpilih (cloud < 10%)
    2. ERA5-Land Surface Temperature — untuk tanggal yang sesuai

Output:
    dataset/raw/landsat_java/<scene_id>_ST_B10.tif
    dataset/raw/era5_java/<date}_era5_lst.nc

Cara pakai:
    python backend/scripts/download_java_gee.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import ee

# --------------------------------------------------------------------------- #
#  Konfigurasi
# --------------------------------------------------------------------------- #

PROJECT_ID = "thermal-image-super-resolution"
SCALE_LANDSAT = 30  # 30m resolution
SCALE_ERA5 = 1000   # ~1km resolution

# Path ke selected_scenes.json
SCENES_JSON = Path(__file__).resolve().parents[2] / "dataset" / "metadata" / "selected_scenes.json"
OUT_LANDSAT = Path(__file__).resolve().parents[2] / "dataset" / "raw" / "landsat_java"
OUT_ERA5 = Path(__file__).resolve().parents[2] / "dataset" / "raw" / "era5_java"


def _java_aoi():
    """AOI Pulau Jawa — dipanggil setelah ee.Initialize()."""
    return ee.Geometry.Rectangle([105.0, -9.0, 115.0, -5.4])


# --------------------------------------------------------------------------- #
#  Download Landsat Thermal
# --------------------------------------------------------------------------- #

def download_landsat_scenes(scenes: List[dict], dry_run: bool = False) -> None:
    """Download ST_B10 band untuk setiap scene."""
    OUT_LANDSAT.mkdir(parents=True, exist_ok=True)

    for i, scene in enumerate(scenes, 1):
        gee_id = scene["gee_id"]
        scene_id = scene["scene_id"]
        date = scene["date"]
        cloud = scene["cloud"]
        filename = f"{scene_id}_ST_B10.tif"
        filepath = OUT_LANDSAT / filename

        if filepath.exists():
            print(f"[{i}/{len(scenes)}] SKIP (sudah ada): {filename}")
            continue

        print(f"[{i}/{len(scenes)}] Download: {scene_id} | {date} | cloud={cloud}%")

        if dry_run:
            print(f"  (dry-run) -> {filepath}")
            continue

        try:
            # Full asset path: LANDSAT/LC09/C02/T1_L2/{system:index}
            img = ee.Image(f"LANDSAT/LC09/C02/T1_L2/{gee_id}").select("ST_B10")

            # Clip ke AOI Pulau Jawa
            clipped = img.clip(_java_aoi())

            url = clipped.getDownloadURL({
                "name": scene_id,
                "scale": SCALE_LANDSAT,
                "crs": "EPSG:4326",
                "region": _java_aoi(),
                "filePerBand": False,
            })
            print(f"  URL: {url[:80]}...")

            # Download via urllib
            import urllib.request
            urllib.request.urlretrieve(url, str(filepath))
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"  OK: {size_mb:.1f} MB -> {filepath}")

        except Exception as e:
            print(f"  FAIL: {e}")


# --------------------------------------------------------------------------- #
#  Download ERA5-Land
# --------------------------------------------------------------------------- #

def download_era5_for_dates(scenes: List[dict], dry_run: bool = False) -> None:
    """Download ERA5-Land surface temperature untuk setiap tanggal scene."""
    OUT_ERA5.mkdir(parents=True, exist_ok=True)

    # Ambil tanggal unik
    dates = sorted(set(s["date"] for s in scenes))
    print(f"\n=== ERA5: {len(dates)} tanggal unik ===")

    for i, date in enumerate(dates, 1):
        filename = f"{date}_era5_lst.nc"
        filepath = OUT_ERA5 / filename

        if filepath.exists():
            print(f"[{i}/{len(dates)}] SKIP (sudah ada): {filename}")
            continue

        print(f"[{i}/{len(dates)}] ERA5: {date}")

        if dry_run:
            print(f"  (dry-run) -> {filepath}")
            continue

        try:
            # ERA5-Land hourly — surface temperature band
            era5_img = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY") \
                .filterDate(date + "T00:00:00", date + "T23:59:59") \
                .select("temperature_2m") \
                .first()

            if era5_img is None:
                print(f"  SKIP: ERA5 tidak tersedia untuk {date}")
                continue

            # Clip ke AOI
            clipped = era5_img.clip(_java_aoi())

            url = clipped.getDownloadURL({
                "name": f"era5_{date}",
                "scale": SCALE_ERA5,
                "crs": "EPSG:4326",
                "region": _java_aoi(),
                "filePerBand": False,
            })

            import urllib.request
            urllib.request.urlretrieve(url, str(filepath))
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"  OK: {size_mb:.1f} MB -> {filepath}")

        except Exception as e:
            print(f"  FAIL: {e}")


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Download data Pulau Jawa dari GEE")
    parser.add_argument("--dry-run", action="store_true", help="Cetak rencana tanpa download")
    args = parser.parse_args()

    print("=" * 60)
    print("Download Data Pulau Jawa dari Google Earth Engine")
    print("=" * 60)

    ee.Initialize(project=PROJECT_ID)
    print(f"Project: {PROJECT_ID}")
    print(f"AOI: 105.0–115.0 lon, -9.0 to -5.4 lat")

    if not SCENES_JSON.exists():
        print(f"ERROR: {SCENES_JSON} tidak ditemukan.")
        sys.exit(1)

    scenes = json.loads(SCENES_JSON.read_text())
    print(f"Scene terpilih: {len(scenes)}")
    print(f"Output Landsat: {OUT_LANDSAT}")
    print(f"Output ERA5: {OUT_ERA5}")
    print()

    # 1. Download Landsat
    print("--- Landsat 9 Thermal (ST_B10) ---")
    download_landsat_scenes(scenes, dry_run=args.dry_run)

    # 2. Download ERA5
    print("\n--- ERA5-Land Surface Temperature ---")
    download_era5_for_dates(scenes, dry_run=args.dry_run)

    print("\n" + "=" * 60)
    print("SELESAI")
    print(f"Landsat: {len(list(OUT_LANDSAT.glob('*.tif')))} file")
    print(f"ERA5: {len(list(OUT_ERA5.glob('*.nc')))} file")
    print("=" * 60)


if __name__ == "__main__":
    main()
