"""Unduh hasil ekspor ulang (EE v2) dari Google Drive ke folder lokal.

Folder Drive: `ThermalSR_EE_v2` (lihat `backend/scripts/export_ee_v2.py`).
Tujuan lokal: `EE_Downloads_v2/` — sengaja TERPISAH dari dataset kiriman
(`EE_Downloads-20261117T...`) supaya hasil exp_002/004 tetap bisa direproduksi.

Contoh:
    .venv/Scripts/python.exe backend/scripts/download_ee_v2.py
    .venv/Scripts/python.exe backend/scripts/download_ee_v2.py --only WestJava
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_from_drive_ee import (cari_folder, download_file,  # noqa: E402
                                    get_access_token, list_drive_files)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "EE_Downloads_v2"
FOLDER = "ThermalSR_EE_v2"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="hanya berkas yang namanya memuat teks ini")
    ap.add_argument("--timpa", action="store_true", help="unduh ulang walau sudah ada")
    args = ap.parse_args()

    token = get_access_token()
    print("Access token: OK")
    folder_id = cari_folder(token, FOLDER)
    files = [f for f in list_drive_files(token, folder_id)
             if f["name"].lower().endswith((".tif", ".tiff"))]
    if args.only:
        files = [f for f in files if args.only in f["name"]]
    print(f"Berkas GeoTIFF di Drive: {len(files)}\n")
    if not files:
        raise SystemExit("Tidak ada berkas. Pastikan task ekspor sudah COMPLETED.")

    ok = 0
    for i, f in enumerate(sorted(files, key=lambda x: x["name"]), 1):
        print(f"[{i}/{len(files)}] {f['name']}")
        if download_file(f["id"], f["name"], OUT, token, args.timpa):
            ok += 1
    print(f"\nBerhasil: {ok}/{len(files)} → {OUT}")


if __name__ == "__main__":
    main()