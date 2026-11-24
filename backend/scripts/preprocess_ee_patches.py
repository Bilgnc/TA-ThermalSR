"""Adaptor dataset Earth Engine (dari pembimbing) → patch .npy siap latih.

Berbeda dari `preprocess_java_patches.py` (dataset lama: DN ST_B10 + QA_PIXEL),
berkas EE sudah berupa **LST Kelvin** + **NDVI** dalam satu GeoTIFF, tanpa QA_PIXEL.
Karena itu skrip ini:

1. mengubah LST Kelvin → Celsius (tanpa menyentuh berkas asli),
2. membangun mask valid dari rentang fisik LST (bukan dari QA_PIXEL),
3. memotong grid menjadi patch HR (default 256×256) dengan padding kelipatan patch,
4. membuat LR 4× memakai protokol kanonik `make_lr` (bicubic order=3 + anti-alias),
5. menyimpan `hr/`, `lr/`, `mask/` (+ `ndvi/` opsional) per split spasial.

NDVI TIDAK dipakai sebagai kanal masukan (lihat docs/analisa_dataset_EE_20261117.md):
nilainya masih di luar [−1,1] dan NDVI 30 m = kebocoran resolusi. Disimpan hanya
sebagai band pendamping untuk eksperimen ablasi setelah ekspor ulang.

Contoh:
    .venv/Scripts/python.exe backend/scripts/preprocess_ee_patches.py \
        --src EE_Downloads-20261117T080352Z-1-001/EE_Downloads \
        --out dataset/processed/ee_patches_256 \
        --patch-size 256 --stride 128 --min-valid 0.9 --save-ndvi
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import make_lr  # noqa: E402

# Split spasial default: provinsi berbeda tidak saling tumpang tindih, sehingga
# tidak ada kebocoran antar-tanggal (Jaccard area valid antar tanggal 0,87–0,98).
DEFAULT_SPLIT = {"WestJava": "train", "CentralJava": "val", "EastJava": "test"}

# Rentang LST fisik untuk Jawa (Kelvin). Di luar ini = artefak tepi mask.
LST_MIN_K = 250.0
LST_MAX_K = 345.0

# Rentang Celsius untuk penyimpanan (mengikuti configs/exp_001.yaml).
TEMP_MIN_C = -10.0
TEMP_MAX_C = 90.0


def load_ee_pair(path: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Baca satu GeoTIFF EE → (ndvi, lst_kelvin, meta). Band 1 = NDVI, band 2 = LST."""
    with rasterio.open(path) as ds:
        if ds.count < 2:
            raise ValueError(f"{path}: butuh 2 band (NDVI, LST), ditemukan {ds.count}")
        ndvi = ds.read(1).astype(np.float32)
        lst = ds.read(2).astype(np.float32)
        meta = {
            "file": os.path.basename(path),
            "height": ds.height,
            "width": ds.width,
            "crs": str(ds.crs),
            "res_deg": [float(ds.res[0]), float(ds.res[1])],
            "bounds": [float(v) for v in ds.bounds],
        }
    return ndvi, lst, meta


def load_ee_raw(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Baca GeoTIFF hasil ekspor v2 (band mentah) → (ndvi, lst_kelvin, qa_valid, meta).

    Band yang diharapkan: SR_B4, SR_B5, ST_B10, QA_PIXEL (urutan sesuai ekspor).
    Bila rasterio membaca deskripsi band, pemetaan dilakukan berdasarkan nama;
    kalau tidak ada, dipakai urutan posisi.

    Perhitungan:
      * LST   : ST_B10 DN × 0.00341802 + 149.0  (USGS, Kelvin) — DEC-019
      * NDVI  : (B5−B4)/(B5+B4) setelah skala reflectance ×2.75e-5 − 0.2,
                di-clip ke [−1, 1] dan hanya dihitung pada penyebut > 0
                (memperbaiki bug nilai ±5.800 pada ekspor lama).
      * mask  : bit QA_PIXEL fill/dilated/cirrus/cloud/shadow = 0 (DEC-011/016).
    """
    with rasterio.open(path) as ds:
        names = [str(d).upper() for d in (ds.descriptions or [])]
        idx = {n: i + 1 for i, n in enumerate(names)}
        need = ["SR_B4", "SR_B5", "ST_B10", "QA_PIXEL"]
        if all(n in idx for n in need):
            b4 = ds.read(idx["SR_B4"]).astype(np.float32)
            b5 = ds.read(idx["SR_B5"]).astype(np.float32)
            st = ds.read(idx["ST_B10"]).astype(np.float32)
            qa = ds.read(idx["QA_PIXEL"]).astype(np.uint16)
        elif ds.count >= 4:
            b4, b5, st, qa = (ds.read(i).astype(np.float32) for i in (1, 2, 3))
            qa = ds.read(4).astype(np.uint16)
        else:
            raise ValueError(f"{path}: butuh 4 band mentah (SR_B4,SR_B5,ST_B10,QA_PIXEL), "
                             f"ditemukan {ds.count} ({names})")
        meta = {
            "file": os.path.basename(path), "height": ds.height, "width": ds.width,
            "crs": str(ds.crs), "res_deg": [float(ds.res[0]), float(ds.res[1])],
            "bounds": [float(v) for v in ds.bounds], "band_names": names,
        }

    lst_k = st * 0.00341802 + 149.0
    # Reflectance → [0,1] (nilai negatif tetap dipertahankan sebelum clip rasio)
    r4 = b4 * 2.75e-5 - 0.2
    r5 = b5 * 2.75e-5 - 0.2
    denom = r5 + r4
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(np.abs(denom) > 1e-4, (r5 - r4) / denom, np.nan)
    ndvi = np.clip(ndvi, -1.0, 1.0).astype(np.float32)

    qa_valid = np.ones_like(qa, dtype=bool)
    for bit in (0, 1, 2, 3, 4):          # fill, dilated, cirrus, cloud, shadow
        qa_valid &= ((qa & np.uint16(1 << bit)) == 0)
    return ndvi, lst_k, qa_valid, meta


def build_valid_mask(lst_k: np.ndarray, ndvi: np.ndarray,
                     lst_min_k: float = LST_MIN_K,
                     lst_max_k: float = LST_MAX_K) -> np.ndarray:
    """Mask valid: LST finite dan berada dalam rentang fisik.

    NDVI sengaja tidak dipakai sebagai syarat valid karena nilainya belum sah
    (banyak piksel di luar [−1,1]); memakainya akan membuang piksel LST yang benar.
    """
    return np.isfinite(lst_k) & (lst_k >= lst_min_k) & (lst_k <= lst_max_k) & np.isfinite(ndvi)


def pad_to_multiple(arr: np.ndarray, mult: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad bawah/kanan dengan NaN supaya H dan W kelipatan `mult`."""
    h, w = arr.shape[:2]
    ph = (-h) % mult
    pw = (-w) % mult
    if ph == 0 and pw == 0:
        return arr, (0, 0)
    pad = ((0, ph), (0, pw)) + ((0, 0),) * (arr.ndim - 2)
    return np.pad(arr, pad, mode="constant", constant_values=np.nan), (ph, pw)


def extract_scene(path: str, province: str, split: str, out_dir: str,
                  patch: int, stride: int, scale: int, min_valid: float,
                  save_ndvi: bool, write: bool = True,
                  mode: str = "derived") -> dict:
    if mode == "raw":
        ndvi, lst_k, qa_valid, meta = load_ee_raw(path)
        valid = build_valid_mask(lst_k, ndvi) & qa_valid
    else:
        ndvi, lst_k, meta = load_ee_pair(path)
        valid = build_valid_mask(lst_k, ndvi)

    # Celsius; piksel tidak valid = NaN (tidak pernah diisi 0 supaya statistik bersih).
    lst_c = lst_k - 273.15
    hr_full = np.where(valid, lst_c, np.nan).astype(np.float32)
    ndvi_full = np.clip(ndvi, -1.0, 1.0).astype(np.float32)

    # Grid harus kelipatan patch dan kelipatan faktor skala.
    mult = int(np.lcm(patch, scale))
    hr_pad, pads = pad_to_multiple(hr_full, mult)
    valid_pad, _ = pad_to_multiple(valid.astype(np.float32), mult)
    valid_pad = np.nan_to_num(valid_pad, nan=0.0) > 0.5
    ndvi_pad, _ = pad_to_multiple(ndvi_full, mult)

    h, w = hr_pad.shape
    scene_stem = Path(path).stem.replace("_Landsat_LST_NDVI", "")

    dirs = {k: os.path.join(out_dir, split, k) for k in ("hr", "lr", "mask")}
    if save_ndvi:
        dirs["ndvi"] = os.path.join(out_dir, split, "ndvi")
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    stats: dict = {"slots": 0, "skipped": 0, "accepted": 0, "accepted_partial": 0,
                   "bad_lr_shape": 0}
    kept_ids = []
    min_px = min_valid * patch * patch

    for r0 in range(0, h - patch + 1, stride):
        for c0 in range(0, w - patch + 1, stride):
            stats["slots"] += 1
            vm = valid_pad[r0:r0 + patch, c0:c0 + patch]
            if int(vm.sum()) < min_px:
                stats["skipped"] += 1
                continue

            hr = hr_pad[r0:r0 + patch, c0:c0 + patch].copy()
            lr = make_lr(hr, scale, mode="bicubic", valid_mask=vm)
            if lr.shape[:2] != (patch // scale, patch // scale):
                stats["bad_lr_shape"] += 1
                continue

            pid = f"{scene_stem}_r{r0:05d}c{c0:05d}"
            if write:
                np.save(os.path.join(dirs["hr"], f"{pid}.npy"), hr)
                np.save(os.path.join(dirs["lr"], f"{pid}.npy"), lr.astype(np.float32))
                np.save(os.path.join(dirs["mask"], f"{pid}.npy"), vm.astype(np.uint8))
                if save_ndvi:
                    np.save(os.path.join(dirs["ndvi"], f"{pid}.npy"),
                            ndvi_pad[r0:r0 + patch, c0:c0 + patch].astype(np.float32))
            kept_ids.append(pid)
            stats["accepted"] += 1
            stats["accepted_partial"] += int(not vm.all())

    stats["scene_valid_frac"] = round(float(valid.mean()), 4)
    stats["scene_pixels"] = int(valid.size)
    stats.update({"province": province, "split": split, "pad_hw": list(pads),
                  "scene": scene_stem, "n_kept_ids": len(kept_ids)})
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="EE_Downloads-20261117T080352Z-1-001/EE_Downloads",
                    help="folder berisi *_Landsat_LST_NDVI_*.tif")
    ap.add_argument("--out", default="dataset/processed/ee_patches_256",
                    help="folder output (berisi train/val/test)")
    ap.add_argument("--patch-size", type=int, default=256, help="ukuran patch HR")
    ap.add_argument("--scale", type=int, default=4, help="faktor upscale (LR = patch/scale)")
    ap.add_argument("--stride", type=int, default=None,
                    help="langkah antar patch (default = patch-size)")
    ap.add_argument("--min-valid", type=float, default=0.9,
                    help="fraksi minimum piksel valid per patch (0–1)")
    ap.add_argument("--save-ndvi", action="store_true",
                    help="simpan NDVI sebagai band pendamping (bukan kanal masukan)")
    ap.add_argument("--only", default=None,
                    help="proses hanya berkas yang namanya memuat teks ini")
    ap.add_argument("--pattern", default="*_Landsat_LST_NDVI_*.tif",
                    help="pola nama berkas; untuk hasil ekspor v2: '*_v2_*.tif'")
    ap.add_argument("--mode", default="derived", choices=["derived", "raw"],
                    help="'derived' = band NDVI+LST hasil ekspor lama; "
                         "'raw' = SR_B4/SR_B5/ST_B10/QA_PIXEL hasil ekspor v2")
    ap.add_argument("--dry-run", action="store_true", help="hitung saja, tanpa menulis .npy")
    args = ap.parse_args()

    stride = args.stride or args.patch_size
    files = sorted(glob.glob(os.path.join(args.src, args.pattern)))
    if args.only:
        files = [f for f in files if args.only in os.path.basename(f)]
    if not files:
        raise SystemExit(f"tidak ada berkas *_Landsat_LST_NDVI_*.tif di {args.src}")

    out_dir = args.out if not args.dry_run else os.path.join(
        os.environ.get("TMPDIR", "."), "_dryrun_ee")
    print("=" * 72)
    print("EKSTRAKSI PATCH DATASET EE")
    print("=" * 72)
    print(f"src        : {args.src}")
    print(f"out        : {out_dir}{'  (DRY RUN)' if args.dry_run else ''}")
    print(f"patch/scale: {args.patch_size} → {args.patch_size // args.scale} (faktor {args.scale})")
    print(f"stride     : {stride}   min-valid: {args.min_valid:.0%}")
    print(f"berkas     : {len(files)}")
    print()

    manifest = {"config": vars(args), "scenes": [], "totals": {}}
    per_split = Counter()

    for i, f in enumerate(files, 1):
        province = os.path.basename(f).split("_")[0]
        split = DEFAULT_SPLIT.get(province, "train")
        print(f"[{i}/{len(files)}] {os.path.basename(f)} → {split}")
        st = extract_scene(f, province, split, out_dir, args.patch_size, stride,
                           args.scale, args.min_valid, args.save_ndvi,
                           write=not args.dry_run, mode=args.mode)
        manifest["scenes"].append(st)
        per_split[split] += st["accepted"]
        print(f"     valid scene {st['scene_valid_frac']*100:.1f}% | "
              f"diterima {st['accepted']}/{st['slots']} slot "
              f"({st['accepted_partial']} sebagian) | pad {st['pad_hw']}")

    manifest["totals"] = dict(per_split)
    print()
    print("=" * 72)
    for k, v in sorted(manifest["totals"].items()):
        print(f"{k:6s}: {v} patch")
    print(f"TOTAL : {sum(manifest['totals'].values())} patch")
    print("=" * 72)

    if not args.dry_run:
        os.makedirs(out_dir, exist_ok=True)
        man_path = os.path.join(out_dir, "manifest.json")
        with open(man_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)
        print(f"manifest: {man_path}")


if __name__ == "__main__":
    main()