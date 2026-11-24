"""Download semua file GeoTIFF dari Google Drive folder ThermalSR_Java.

Pakai access token dari Earth Engine credentials (scopes include Drive).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
import urllib.parse
from pathlib import Path

import ee

# --------------------------------------------------------------------------- #
PROJECT_ID = "thermal-image-super-resolution"
DRIVE_FOLDER_ID = "1r78AfQVzZojY-O71I_QG-de3SPSLbKuN"

OUT_LANDSAT = Path(__file__).resolve().parents[2] / "dataset" / "raw" / "landsat_java"
OUT_ERA5 = Path(__file__).resolve().parents[2] / "dataset" / "raw" / "era5_java"


def get_access_token() -> str:
    """Dapatkan access token dari EE credentials."""
    import ee.oauth as oauth

    ee_config = os.path.expanduser("~/.config/earthengine/credentials")
    with open(ee_config) as f:
        creds = json.load(f)

    data = urllib.parse.urlencode({
        "client_id": oauth.CLIENT_ID,
        "client_secret": oauth.CLIENT_SECRET,
        "refresh_token": creds["refresh_token"],
        "grant_type": "refresh_token",
    }).encode()

    req = urllib.request.Request(oauth.TOKEN_URI, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    resp = urllib.request.urlopen(req)
    result = json.loads(resp.read())
    return result["access_token"]


def list_drive_files(access_token: str) -> list:
    """List semua file di Google Drive folder."""
    url = (
        f"https://www.googleapis.com/drive/v3/files"
        f"?q=%27{DRIVE_FOLDER_ID}%27+in+parents"
        f"&pageSize=100"
        f"&fields=files(id,name,mimeType,size)"
    )
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {access_token}")
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read()).get("files", [])


def download_file(file_id: str, filename: str, out_dir: Path, access_token: str) -> bool:
    """Download satu file dari Drive."""
    out_path = out_dir / filename
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"  SKIP (sudah ada): {filename} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")
        return True

    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {access_token}")

    try:
        with urllib.request.urlopen(req) as resp:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as f:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  OK: {filename} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"  FAIL: {filename} - {e}")
        return False


def main():
    print("=" * 60)
    print("Download Data Pulau Jawa dari Google Drive")
    print("=" * 60)

    ee.Initialize(project=PROJECT_ID)
    access_token = get_access_token()
    print("Access token: OK")

    files = list_drive_files(access_token)
    print(f"Total files di Drive: {len(files)}\n")

    # Pisahkan Landsat dan ERA5
    landsat_files = [f for f in files if f["name"].endswith("_ST_B10.tif")]
    era5_files = [f for f in files if "_era5_lst" in f["name"]]

    print(f"Landsat: {len(landsat_files)} files")
    print(f"ERA5: {len(era5_files)} files\n")

    # Download Landsat
    print("--- Landsat 9 Thermal ---")
    ls_ok = 0
    for i, f in enumerate(landsat_files, 1):
        print(f"[{i}/{len(landsat_files)}] {f['name']}")
        if download_file(f["id"], f["name"], OUT_LANDSAT, access_token):
            ls_ok += 1

    # Download ERA5
    print("\n--- ERA5-Land ---")
    era5_ok = 0
    for i, f in enumerate(era5_files, 1):
        print(f"[{i}/{len(era5_files)}] {f['name']}")
        if download_file(f["id"], f["name"], OUT_ERA5, access_token):
            era5_ok += 1

    # Summary
    print("\n" + "=" * 60)
    print(f"Landsat: {ls_ok}/{len(landsat_files)} downloaded")
    print(f"ERA5: {era5_ok}/{len(era5_files)} downloaded")
    print(f"Total: {ls_ok + era5_ok}/{len(files)}")

    # Cek total size
    ls_size = sum(f.stat().st_size for f in OUT_LANDSAT.glob("*.tif"))
    era5_size = sum(f.stat().st_size for f in OUT_ERA5.glob("*.tif"))
    total_mb = (ls_size + era5_size) / (1024 * 1024)
    print(f"Total size: {total_mb:.1f} MB ({total_mb / 1024:.2f} GB)")
    print("=" * 60)


if __name__ == "__main__":
    main()
