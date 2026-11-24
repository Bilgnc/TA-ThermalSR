"""QA dataset hasil ekspor Earth Engine (EE_Downloads) — analisa & validasi.

Dipakai untuk memeriksa folder hasil unduhan Drive (format:
`<Provinsi>_Landsat_LST_NDVI_<tanggal>.tif` + `<Provinsi>_ERA5_LST_<tanggal>.tif`)
TANPA mengubah berkas apa pun. Semua angka yang dibutuhkan untuk laporan
dihasilkan ulang dari citra asli (band NDVI = band 1, LST Kelvin = band 2).

Contoh:
    .venv/Scripts/python.exe backend/scripts/qa_ee_exports.py \
        --dir EE_Downloads-20261117T080352Z-1-001/EE_Downloads \
        --json outputs/qa_ee_dataset.json

Yang diperiksa:
  1. metadata raster (dtype, CRS, resolusi, grid),
  2. fraksi piksel valid (NaN = tidak valid),
  3. kewajaran NDVI (harus [-1, 1]) dan LST (Kelvin),
  4. pola spasial area valid (mendeteksi footprint scene tunggal),
  5. jumlah patch 256x256 yang 100% / >=90% valid,
  6. tumpang tindih antar tanggal (risiko kebocoran train/val).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import rasterio
from rasterio.windows import Window

PATCH = 256
LST_K_MIN, LST_K_MAX = 250.0, 350.0   # rentang fisik LST Kelvin untuk Java


def _valid(a: np.ndarray) -> np.ndarray:
    """Piksel valid untuk sepasang band (NDVI, LST): finite dan LST > 0."""
    return np.isfinite(a[0]) & np.isfinite(a[1]) & (a[1] > 0)


def inspect_landsat(path: str) -> dict:
    with rasterio.open(path) as ds:
        a = ds.read(masked=False)
        meta = {
            "file": os.path.basename(path),
            "size_mb": round(os.path.getsize(path) / 1e6, 1),
            "height": ds.height, "width": ds.width,
            "bands": ds.count, "dtypes": list(ds.dtypes),
            "crs": str(ds.crs),
            "res_deg": [round(float(ds.res[0]), 8), round(float(ds.res[1]), 8)],
            "bounds": [round(v, 6) for v in ds.bounds],
            "nodata": ds.nodata,
            "band_descriptions": list(ds.descriptions),
            "grid_mod_256": [ds.height % PATCH, ds.width % PATCH],
            "grid_mod_4": [ds.height % 4, ds.width % 4],
        }
    ndvi, lst = a[0], a[1]
    v = _valid(a)
    out = dict(meta)
    out.update({
        "valid_frac": round(float(v.mean()), 4),
        "ndvi_min": round(float(np.nanmin(ndvi[v])), 3) if v.any() else None,
        "ndvi_max": round(float(np.nanmax(ndvi[v])), 3) if v.any() else None,
        "ndvi_in_range_frac": round(float(((ndvi[v] >= -1) & (ndvi[v] <= 1)).mean()), 4) if v.any() else None,
        "ndvi_median": round(float(np.median(ndvi[v & (ndvi >= -1) & (ndvi <= 1)])), 4) if v.any() else None,
        "lst_median_c": round(float(np.median(lst[v]) - 273.15), 2) if v.any() else None,
        "lst_min_k": round(float(np.nanmin(lst[v])), 2) if v.any() else None,
        "lst_max_k": round(float(np.nanmax(lst[v])), 2) if v.any() else None,
        "lst_out_of_physical_frac": round(float(((lst[v] < LST_K_MIN) | (lst[v] > LST_K_MAX)).mean()), 5) if v.any() else None,
    })
    del a

    # pola spasial: fraksi valid per baris/kolom (bukti footprint scene)
    rows = v.mean(axis=1)
    cols = v.mean(axis=0)
    out["valid_row_profile_10"] = [round(float(ch.mean()), 3) for ch in np.array_split(rows, 10)]
    out["valid_col_profile_10"] = [round(float(ch.mean()), 3) for ch in np.array_split(cols, 10)]

    # jumlah patch
    n100 = n90 = n_tot = 0
    with rasterio.open(path) as ds:
        for r0 in range(0, ds.height - PATCH + 1, PATCH):
            for c0 in range(0, ds.width - PATCH + 1, PATCH):
                blk = ds.read(window=Window(c0, r0, PATCH, PATCH))
                m = _valid(blk)
                n_tot += 1
                f = m.mean()
                n100 += f >= 0.999
                n90 += f >= 0.90
    out.update({"patches_256_full": int(n100), "patches_256_ge90": int(n90),
                "patches_256_slots": int(n_tot)})
    return out


def inspect_era5(path: str) -> dict:
    with rasterio.open(path) as ds:
        a = ds.read(1, masked=False)
        meta = {
            "file": os.path.basename(path),
            "height": ds.height, "width": ds.width,
            "crs": str(ds.crs),
            "res_deg": [round(float(ds.res[0]), 6), round(float(ds.res[1]), 6)],
            "bounds": [round(v, 6) for v in ds.bounds],
            "dtype": ds.dtypes[0],
        }
    v = np.isfinite(a) & (a > 0)
    meta.update({
        "valid_frac": round(float(v.mean()), 4),
        "kelvin_min": round(float(a[v].min()), 2) if v.any() else None,
        "kelvin_max": round(float(a[v].max()), 2) if v.any() else None,
        "celsius_median": round(float(np.median(a[v]) - 273.15), 2) if v.any() else None,
    })
    return meta


def group_overlap(masks: dict[str, np.ndarray]) -> dict:
    """Jaccard antar tanggal: >0.8 berarti area yang sama dipakai berulang."""
    names = sorted(masks)
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = masks[names[i]], masks[names[j]]
            if a.shape != b.shape:
                continue
            inter = int((a & b).sum())
            union = int((a | b).sum())
            if union:
                pairs[f"{names[i]} | {names[j]}"] = round(inter / union, 3)
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="folder berisi *.tif hasil ekspor EE")
    ap.add_argument("--json", default=None, help="tulis ringkasan JSON ke path ini")
    args = ap.parse_args()

    landsat = sorted(glob.glob(os.path.join(args.dir, "*_Landsat_*.tif")))
    era5 = sorted(glob.glob(os.path.join(args.dir, "*_ERA5_*.tif")))
    if not landsat:
        raise SystemExit(f"tidak ada berkas *_Landsat_*.tif di {args.dir}")

    report = {"dir": args.dir, "landsat": [], "era5": [], "overlap_per_province": {}}
    masks = defaultdict(dict)

    print(f"{'berkas':58s} {'valid':>7s} {'NDVI ok':>8s} {'LST med':>8s} {'p256':>5s}")
    for f in landsat:
        info = inspect_landsat(f)
        report["landsat"].append(info)
        prov = os.path.basename(f).split("_")[0]
        with rasterio.open(f) as ds:
            masks[prov][os.path.basename(f)] = _valid(ds.read(masked=False))
        print(f"{info['file']:58s} {info['valid_frac']*100:6.1f}% "
              f"{(info['ndvi_in_range_frac'] or 0)*100:7.1f}% {info['lst_median_c']:8.2f} "
              f"{info['patches_256_full']:5d}")

    for f in era5:
        info = inspect_era5(f)
        report["era5"].append(info)
        print(f"{info['file']:58s} {info['valid_frac']*100:6.1f}% (ERA5, darat)")

    for prov, m in masks.items():
        report["overlap_per_province"][prov] = group_overlap(m)

    total_full = sum(x["patches_256_full"] for x in report["landsat"])
    total_ge90 = sum(x["patches_256_ge90"] for x in report["landsat"])
    report["summary"] = {
        "n_landsat": len(landsat), "n_era5": len(era5),
        "patches_256_full_total": total_full,
        "patches_256_ge90_total": total_ge90,
        "mean_valid_frac": round(float(np.mean([x["valid_frac"] for x in report["landsat"]])), 4),
    }
    print("\nTOTAL patch 256x256 100% valid:", total_full, "| >=90%:", total_ge90)

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("JSON:", args.json)


if __name__ == "__main__":
    main()