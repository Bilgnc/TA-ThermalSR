"""Unduh GeoTIFF hasil ekspor Earth Engine dari folder Drive ThermalSR_Java.

Folder dicari berdasarkan NAMA (bukan ID hardcoded), sehingga akun/project baru
tetap bekerja. Memakai access token dari kredensial Earth Engine (scope Drive).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import ee

PROJECT_ID = os.environ.get("GEE_PROJECT", "thermal-ta")
FOLDER_NAME = "ThermalSR_Java"

OUT_LANDSAT = Path(__file__).resolve().parents[2] / "dataset" / "raw" / "landsat_java"
OUT_ERA5 = Path(__file__).resolve().parents[2] / "dataset" / "raw" / "era5_java"


def get_access_token() -> str:
    import ee.oauth as oauth

    with open(os.path.expanduser("~/.config/earthengine/credentials")) as f:
        creds = json.load(f)
    data = urllib.parse.urlencode({
        "client_id": oauth.CLIENT_ID,
        "client_secret": oauth.CLIENT_SECRET,
        "refresh_token": creds["refresh_token"],
        "grant_type": "refresh_token",
    }).encode()
    req = urllib.request.Request(oauth.TOKEN_URI, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    return json.loads(urllib.request.urlopen(req).read())["access_token"]


def _get_json(url: str, token: str) -> dict:
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {token}")
    return json.loads(urllib.request.urlopen(req).read())


def cari_folder(token: str, nama: str = FOLDER_NAME) -> str:
    q = urllib.parse.quote(
        f"name = '{nama}' and mimeType = 'application/vnd.google-apps.folder' "
        f"and trashed = false")
    url = (f"https://www.googleapis.com/drive/v3/files?q={q}"
           f"&orderBy=createdTime%20desc&pageSize=10"
           f"&fields=files(id,name,createdTime)")
    files = _get_json(url, token).get("files", [])
    if not files:
        raise SystemExit(f"Folder '{nama}' tidak ditemukan di Drive akun ini.")
    f = files[0]
    print(f"Folder: {f['name']} · id={f['id']} · dibuat {f.get('createdTime', '?')}")
    return f["id"]


def list_drive_files(token: str, folder_id: str) -> list:
    url = (f"https://www.googleapis.com/drive/v3/files?q='{folder_id}'+in+parents"
           f"&pageSize=200&fields=files(id,name,mimeType,size)")
    return _get_json(url, token).get("files", [])


def download_file(file_id: str, filename: str, out_dir: Path, token: str,
                  timpa: bool = False) -> bool:
    out_path = out_dir / filename
    if out_path.exists() and out_path.stat().st_size > 0 and not timpa:
        print(f"  SKIP (sudah ada): {filename} ({out_path.stat().st_size/1048576:.1f} MB)")
        return True
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req) as resp:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        print(f"  OK: {filename} ({out_path.stat().st_size/1048576:.1f} MB)")
        return True
    except Exception as e:
        print(f"  FAIL: {filename} - {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="Hanya berkas yang namanya mengandung teks ini.")
    ap.add_argument("--timpa", action="store_true", help="Unduh ulang walau sudah ada.")
    ap.add_argument("--folder-id", default=None, help="Lewati pencarian nama folder.")
    args = ap.parse_args()

    print("=" * 60)
    print("Download hasil ekspor Earth Engine")
    print("=" * 60)

    ee.Initialize(project=PROJECT_ID)
    token = get_access_token()
    print("Access token: OK")

    folder_id = args.folder_id or cari_folder(token)
    files = list_drive_files(token, folder_id)
    if args.only:
        files = [f for f in files if args.only in f["name"]]
    files = [f for f in files if f["name"].lower().endswith((".tif", ".tiff"))]
    print(f"Berkas GeoTIFF: {len(files)}\n")
    if not files:
        raise SystemExit("Tidak ada berkas yang cocok.")

    ok = 0
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f['name']}")
        tujuan = OUT_ERA5 if "_era5" in f["name"] else OUT_LANDSAT
        if download_file(f["id"], f["name"], tujuan, token, args.timpa):
            ok += 1

    print("\n" + "=" * 60)
    print(f"Berhasil: {ok}/{len(files)}")
    print("=" * 60)


if __name__ == "__main__":
    main()