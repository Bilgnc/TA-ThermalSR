"""Definisikan split holdout SPASIAL (test) dari patch yang sudah ada.

Latar: `dataset/splits/` kosong dan split `test` belum ada, sehingga belum ada
holdout untuk klaim generalisasi. Script ini memetakan setiap patch ke
lon/lat-nya, lalu memilih blok geografis sebagai holdout.

Pemetaan: nama patch `{scene}_r{row:04d}c{col:04d}` → piksel scene
(row*96, col*96) pada grid bersama (origin 105.0°E / −5.4°S, res 0.000269495°).

Default holdout: **Jawa Timur bagian timur (lon ≥ 112.5°E)** — Malang selatan,
Bromo–Semeru, Jember, Banyuwangi. Cukup besar untuk statistik, dan terpisah
geografis dari wilayah barat/tengah.

Pemakaian:
    # lihat rencana saja (tidak mengubah apa pun)
    python backend/scripts/make_spatial_holdout.py

    # tulis definisi
    python backend/scripts/make_spatial_holdout.py --write

    # tulis + salin file ke dataset/processed/patches/test/{hr,lr}
    python backend/scripts/make_spatial_holdout.py --write --materialize

PENTING: selama patch holdout masih ada di dalam train/val, angka evaluasi
BUKAN uji buta. Untuk klaim generalisasi: keluarkan patch ini dari train/val
lalu latih ulang (lihat README di dataset/splits/).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from collections import Counter

PATCH_RE = re.compile(r"^(?P<scene>.+)_r(?P<row>\d{4})c(?P<col>\d{4})$")
PATCH_HR = 96
ORIGIN_LON, ORIGIN_LAT = 105.0, -5.40
RES = 0.000269495          # deg/piksel (grid bersama semua scene)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PATCHES = os.path.join(ROOT, "dataset", "processed", "patches")
SPLITS_DIR = os.path.join(ROOT, "dataset", "splits")


def patch_center(scene: str, row: int, col: int) -> tuple[float, float]:
    """Kembalikan (lon, lat) pusat patch."""
    x = col * PATCH_HR + PATCH_HR / 2
    y = row * PATCH_HR + PATCH_HR / 2
    return ORIGIN_LON + x * RES, ORIGIN_LAT - y * RES


def collect(split: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(PATCHES, split, "hr", "*.npy"))):
        name = os.path.splitext(os.path.basename(f))[0]
        m = PATCH_RE.match(name)
        if not m:
            continue
        scene = m.group("scene")
        row, col = int(m.group("row")), int(m.group("col"))
        lon, lat = patch_center(scene, row, col)
        out.append({"name": name, "split": split, "scene": scene,
                    "row": row, "col": col, "lon": lon, "lat": lat})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lon-min", type=float, default=112.5,
                    help="Batas barat holdout (default 112.5°E = Jawa Timur timur)")
    ap.add_argument("--lon-max", type=float, default=999.0)
    ap.add_argument("--lat-min", type=float, default=-99.0)
    ap.add_argument("--lat-max", type=float, default=0.0)
    ap.add_argument("--write", action="store_true", help="Tulis dataset/splits/")
    ap.add_argument("--materialize", action="store_true",
                    help="Salin patch holdout ke processed/patches/test/{hr,lr}")
    args = ap.parse_args()

    allp = collect("train") + collect("val")
    if not allp:
        sys.exit("Tidak ada patch ditemukan di train/val.")

    def in_holdout(p):
        return (args.lon_min <= p["lon"] <= args.lon_max
                and args.lat_min <= p["lat"] <= args.lat_max)

    ho = [p for p in allp if in_holdout(p)]
    rest = [p for p in allp if not in_holdout(p)]

    print("=" * 68)
    print("RENCANA SPLIT HOLDOUT SPASIAL")
    print(f"lon {args.lon_min}–{args.lon_max} | lat {args.lat_min}–{args.lat_max}")
    print("=" * 68)
    print(f"total patch train+val : {len(allp):,}")
    print(f"holdout (test)        : {len(ho):,} ({100*len(ho)/len(allp):.1f}%)")
    print(f"sisa train/val        : {len(rest):,}")
    print("\nper split:")
    for s in ("train", "val"):
        n_all = sum(1 for p in allp if p["split"] == s)
        n_ho = sum(1 for p in ho if p["split"] == s)
        print(f"  {s:5s}: {n_all:>7,} → holdout {n_ho:>7,} ({100*n_ho/max(n_all,1):.1f}%)")
    print("\nper scene (holdout):")
    c = Counter(p["scene"] for p in ho)
    for scene, n in c.most_common():
        yrs = scene[9:13]
        print(f"  {scene} ({yrs}): {n:>7,}")
    if ho:
        lons = [p["lon"] for p in ho]; lats = [p["lat"] for p in ho]
        print(f"\nbbox holdout: lon {min(lons):.3f}–{max(lons):.3f} | "
              f"lat {min(lats):.3f}–{max(lats):.3f}")

    if not args.write:
        print("\n(dry-run — tambahkan --write untuk menyimpan definisi)")
        return

    os.makedirs(SPLITS_DIR, exist_ok=True)
    payload = {
        "protocol": "spatial_holdout",
        "definition": {"lon_min": args.lon_min, "lon_max": args.lon_max,
                       "lat_min": args.lat_min, "lat_max": args.lat_max},
        "counts": {"total": len(allp), "holdout": len(ho), "remaining": len(rest)},
        "per_split": {s: {"total": sum(1 for p in allp if p["split"] == s),
                          "holdout": sum(1 for p in ho if p["split"] == s)}
                      for s in ("train", "val")},
        "warning": ("Patch holdout MASIH ada di train/val. Keluarkan dulu dan "
                    "latih ulang sebelum memakai split ini sebagai uji buta."),
        "holdout_patches": sorted(p["name"] for p in ho),
    }
    out_json = os.path.join(SPLITS_DIR, "spatial_holdout.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nTERSIMPAN: {out_json}")

    if args.materialize:
        for sub in ("hr", "lr"):
            os.makedirs(os.path.join(PATCHES, "test", sub), exist_ok=True)
        n_copied = 0
        for p in ho:
            for sub in ("hr", "lr"):
                src = os.path.join(PATCHES, p["split"], sub, p["name"] + ".npy")
                dst = os.path.join(PATCHES, "test", sub, p["name"] + ".npy")
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    n_copied += 1
        print(f"MATERIALIZED: {n_copied} file disalin ke {PATCHES}\\test\\")
        print("CATATAN: file train/val BELUM dihapus (latih ulang dulu, "
              "lalu hapus dengan --prune).")

    print("\nLANGKAH BERIKUTNYA (untuk klaim uji buta):")
    print("  1. Keluarkan patch holdout dari train/val (script ini belum menghapus).")
    print("  2. Latih ulang model dengan train/val bersih.")
    print("  3. Evaluasi: python backend/scripts/evaluate_arch.py --arch <x> --split test")


if __name__ == "__main__":
    main()