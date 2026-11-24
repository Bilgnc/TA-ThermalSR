"""Ekspor ulang dataset EE sendiri (v2): mosaic + band mentah + QA_PIXEL.

Kenapa perlu: ekspor pertama (dari pembimbing) memakai `collection.first()` sehingga
hanya SATU scene yang terekspor (tutupan 4–15% pada 11/15 berkas), hanya menyertakan
NDVI + LST jadi (tidak bisa dibalik ke SR_B4/SR_B5), dan tanpa QA_PIXEL
(mask awan tidak bisa dijalankan). Skrip ini mengekspor ulang ke Drive dengan:

  * mosaic SEMUA scene pada tanggal yang sama (bukan first()),
  * band mentah: SR_B4, SR_B5, ST_B10, QA_PIXEL (uint16),
  * bbox dan tanggal yang SAMA dengan dataset kiriman, supaya sebanding,
  * scale 30 m, CRS EPSG:4326 (sama seperti ekspor lama).

Contoh:
    .venv/Scripts/python.exe backend/scripts/export_ee_v2.py --dry-run
    .venv/Scripts/python.exe backend/scripts/export_ee_v2.py --start
    .venv/Scripts/python.exe backend/scripts/export_ee_v2.py --status
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import rasterio

PROJECT = os.environ.get("GEE_PROJECT", "thermal-ta")
DRIVE_FOLDER = "ThermalSR_EE_v2"
BANDS = ["SR_B4", "SR_B5", "ST_B10", "QA_PIXEL"]

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "EE_Downloads-20261117T080352Z-1-001" / "EE_Downloads"

# Tanggal diambil dari nama berkas kiriman → dijamin sama dengan dataset asli.
AREAS = {
    "CentralJava": ["2021-07-25", "2022-08-29", "2023-08-16", "2024-08-18", "2025-07-20"],
    "EastJava": ["2021-07-25", "2022-08-22", "2023-08-16", "2024-08-18", "2025-07-20"],
    "WestJava": ["2020-08-28", "2021-07-30", "2023-07-20", "2024-07-22", "2025-08-26"],
}


def init_ee():
    import ee
    ee.Initialize(project=PROJECT)
    return ee


def bbox_of(area: str, date: str):
    """Bbox dari berkas kiriman (dijamin identik dengan ekspor pertama)."""
    p = SRC / f"{area}_Landsat_LST_NDVI_{date}.tif"
    if not p.exists():
        raise FileNotFoundError(p)
    with rasterio.open(p) as ds:
        b = ds.bounds
    return b.left, b.bottom, b.right, b.top


def qa_mask(ee, img):
    """Mask piksel fill / dilated cloud / cirrus / cloud / cloud shadow."""
    qa = img.select("QA_PIXEL")
    m = (qa.bitwiseAnd(1 << 0).eq(0)
         .And(qa.bitwiseAnd(1 << 1).eq(0))
         .And(qa.bitwiseAnd(1 << 2).eq(0))
         .And(qa.bitwiseAnd(1 << 3).eq(0))
         .And(qa.bitwiseAnd(1 << 4).eq(0)))
    return img.updateMask(m)


def build_image(ee, area: str, date: str, window_days: int = 0):
    """Mosaic scene pada tanggal (atau jendela ±window_days) setelah masking QA."""
    d0 = ee.Date(date)
    d1 = d0.advance(max(1, window_days), "day")
    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
           .filterDate(d0, d1)
           .filterBounds(ee.Geometry.Rectangle(list(bbox_of(area, date)))))
    n = col.size().getInfo()
    if n == 0:
        return None, 0
    img = col.map(lambda im: qa_mask(ee, im)).mosaic()
    return img, n


def task_info(t) -> dict:
    try:
        s = t.status()
    except Exception as e:  # noqa: BLE001
        return {"state": "ERROR", "error": str(e)[:200], "id": t.id}
    return {
        "id": t.id,
        "description": s.get("description"),
        "state": s.get("state"),
        "attempt": s.get("attempt"),
        "error": s.get("error_message"),
    }


def cmd_dry_run(ee) -> None:
    print(f"{'area':13s} {'tanggal':12s} {'scene':>6s} {'valid':>7s}")
    total = 0
    for area, dates in AREAS.items():
        for date in dates:
            img, n = build_image(ee, area, date, window_days=0)
            if img is None:
                print(f"{area:13s} {date:12s} {'0':>6s} {'-':>7s}  (tidak ada scene)")
                continue
            b = bbox_of(area, date)
            roi = ee.Geometry.Rectangle(list(b))
            frac = (img.select("ST_B10").gt(0)
                    .reduceRegion(ee.Reducer.mean(), roi, 300, maxPixels=int(1e9))
                    .getInfo()["ST_B10"])
            total += 1
            print(f"{area:13s} {date:12s} {n:6d} {frac*100:6.1f}%")
    print(f"\n{total} kombinasi siap diekspor")


def cmd_start(ee) -> None:
    manifest = []
    for area, dates in AREAS.items():
        for date in dates:
            img, n = build_image(ee, area, date, window_days=0)
            params = None
            if img is None:
                img, n = build_image(ee, area, date, window_days=3)
                params = "window3"
            if img is None:
                print(f"[SKIP] {area} {date}: tidak ada scene")
                continue

            b = bbox_of(area, date)
            desc = f"{area}_v2_{date}".replace("-", "")
            task = ee.batch.Export.image.toDrive(
                image=img.select(BANDS).toUint16(),
                description=desc,
                folder=DRIVE_FOLDER,
                fileNamePrefix=desc,
                region=ee.Geometry.Rectangle(list(b)),
                scale=30,
                crs="EPSG:4326",
                maxPixels=int(1e10),
                fileFormat="GeoTIFF",
            )
            task.start()
            manifest.append({"area": area, "date": date, "scenes": n,
                             "task_id": task.id, "description": desc,
                             "fallback": params})
            print(f"[START] {desc}: {n} scene digabung (task {task.id})")

    out = ROOT / "dataset" / "metadata" / "ee_v2_export_tasks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"project": PROJECT, "folder": DRIVE_FOLDER, "bands": BANDS,
                   "created": datetime.now().isoformat(timespec="seconds"),
                   "tasks": manifest}, fh, indent=2, ensure_ascii=False)
    print(f"\nmanifest: {out}\n{len(manifest)} task dikirim ke antrean GEE.")


def cmd_status(ee) -> None:
    p = ROOT / "dataset" / "metadata" / "ee_v2_export_tasks.json"
    with open(p, encoding="utf-8") as fh:
        man = json.load(fh)
    ids = [it["task_id"] for it in man["tasks"]]
    statuses = {s["id"]: s for s in ee.data.getTaskStatus(ids)}
    done = 0
    for it in man["tasks"]:
        s = statuses.get(it["task_id"], {})
        state = s.get("state", "UNKNOWN")
        err = (s.get("error_message") or "")[:60]
        print(f"  {it['description']:28s} {state:12s} {err}")
        if state == "COMPLETED":
            done += 1
    print(f"\n{done}/{len(man['tasks'])} selesai")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="uji cakupan, tanpa ekspor")
    ap.add_argument("--start", action="store_true", help="kirim 15 task ekspor ke GEE")
    ap.add_argument("--status", action="store_true", help="cek status task")
    args = ap.parse_args()

    ee = init_ee()
    if args.dry_run:
        cmd_dry_run(ee)
    elif args.start:
        cmd_start(ee)
    elif args.status:
        cmd_status(ee)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()