"""Export data Pulau Jawa ke Google Drive via Earth Engine batch export.

Karena getDownloadURL punya batas 50MB per request, kita pakai
ee.batch.Export.image.toDrive yang tidak punya batas ukuran.

Output: File GeoTIFF di Google Drive folder 'ThermalSR_Java'
        Setelah export selesai, download manual dari Drive atau
        pakai gdown untuk download otomatis.

Cara pakai:
    python backend/scripts/export_java_gee.py            # export semua
    python backend/scripts/export_java_gee.py --landsat   # hanya landsat
    python backend/scripts/export_java_gee.py --era5      # hanya era5
    python backend/scripts/export_java_gee.py --status    # cek status export
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import ee

# --------------------------------------------------------------------------- #
#  Konfigurasi
# --------------------------------------------------------------------------- #

# Project GCP yang dipakai Earth Engine. Bisa ditimpa env GEE_PROJECT.
# 2026-10-29: akun lama (hibatullahbila59) kena pembatasan layanan; pindah ke
# project "thermal-ta" dengan akun bilalhibatultul@gmail.com.
PROJECT_ID = os.environ.get("GEE_PROJECT", "thermal-ta")
DRIVE_FOLDER = "ThermalSR_Java"
SCALE_LANDSAT = 30  # 30m native Landsat resolution
SCALE_ERA5 = 1000   # ~1km native ERA5-Land resolution

SCENES_JSON = Path(__file__).resolve().parents[2] / "dataset" / "metadata" / "selected_scenes.json"
TASKS_JSON = Path(__file__).resolve().parents[2] / "dataset" / "metadata" / "gee_export_tasks.json"
CLOUD_REPORT_DIR = Path(__file__).resolve().parents[2] / "dataset" / "metadata" / "cloud_reports"
CLOUD_QC_DIR = Path(__file__).resolve().parents[2] / "outputs" / "cloud_qc"
INTERIM_MASKED_DIR = Path(__file__).resolve().parents[2] / "dataset" / "interim" / "cloud_masked"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.cloud_masking import add_landsat_c2_cloud_mask, gee_qa_mask_summary  # noqa: E402


def _java_aoi():
    """AOI Pulau Jawa."""
    return ee.Geometry.Rectangle([105.0, -9.0, 115.0, -5.4])


# --------------------------------------------------------------------------- #
#  Export Landsat
# --------------------------------------------------------------------------- #

def build_masked_landsat_image(gee_id: str, aoi):
    """Bangun citra Landsat C2 L2 yang sudah di-mask QA_PIXEL di Earth Engine.

    Mengembalikan (masked_st, qa_pixel, mask_summary, collection) dengan
    `masked_st` = ST_B10 yang piksel tidak validnya menjadi masked/NoData.

    CATATAN: piksel awan TIDAK diisi nilai apa pun — hanya di-mask. Ini masking,
    bukan cloud removal/rekonstruksi.
    """
    from src.data.cloud_masking import add_landsat_c2_cloud_mask  # noqa: F401

    collection = "LANDSAT/LC09/C02/T1_L2"
    img = ee.Image(f"{collection}/{gee_id}").select(["ST_B10", "QA_PIXEL"]).clip(aoi)
    masked_st, mask_summary = add_landsat_c2_cloud_mask(img, keep_bands=("ST_B10",))
    qa_pixel = img.select("QA_PIXEL")
    return masked_st, qa_pixel, mask_summary, collection


def export_landsat(scenes: List[dict], masked: bool = True,
                   dry_run: bool = False) -> List[dict]:
    """Export Landsat: ST_B10 mentah + (opsional) produk ter-mask + QA_PIXEL.

    Semua keluaran BARU masuk ke folder turunan (`..._ST_B10_masked`,
    `..._QA_PIXEL`); berkas mentah tidak diubah. Laporan audit ditulis ke
    `dataset/metadata/cloud_reports/`.
    """
    aoi = None if dry_run else _java_aoi()   # dry-run tidak menyentuh ee.*
    tasks = []
    CLOUD_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CLOUD_QC_DIR.mkdir(parents=True, exist_ok=True)

    for i, scene in enumerate(scenes, 1):
        gee_id = scene["gee_id"]
        scene_id = scene["scene_id"]
        date = scene["date"]
        cloud = scene["cloud"]
        desc = f"LS9_{scene_id}"

        print(f"[{i}/{len(scenes)}] Export: {scene_id} | {date} | cloud={cloud}%")

        report = {
            "scene_id": scene_id,
            "gee_id": gee_id,
            "date": date,
            "cloud_cover_metadata_pct": cloud,
            "aoi": "105.0,-9.0,115.0,-5.4",
            "scale_m": SCALE_LANDSAT,
            "crs": "EPSG:4326",
            "qa_rules": gee_qa_mask_summary(),
            "collection": "LANDSAT/LC09/C02/T1_L2",
            "outputs": {
                "raw_st_b10": f"{scene_id}_ST_B10.tif",
                "masked_st_b10": f"{scene_id}_ST_B10_masked.tif" if masked else None,
                "qa_pixel": f"{scene_id}_QA_PIXEL.tif" if masked else None,
            },
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dry_run": bool(dry_run),
        }

        try:
            if dry_run:
                # Tidak menyentuh objek ee.* sama sekali (tidak butuh auth/kuota)
                print("   (dry-run) rencana task dicatat, tidak dijalankan")
                report["tasks"] = {"raw": None, "masked": None, "qa": None}
                report["planned_task_descriptions"] = {
                    "raw": desc,
                    "masked": f"{desc}_MASKED" if masked else None,
                    "qa": f"{desc}_QA" if masked else None,
                }
                tasks.append(report)
                with open(CLOUD_REPORT_DIR / f"{scene_id}_cloud_export.json", "w",
                          encoding="utf-8") as f:
                    json.dump(report, f, indent=2)
                continue

            img = ee.Image(f"LANDSAT/LC09/C02/T1_L2/{gee_id}").clip(aoi)

            # 1) produk mentah (dipertahankan)
            raw = img.select("ST_B10")
            t_raw = ee.batch.Export.image.toDrive(
                image=raw, description=desc, folder=DRIVE_FOLDER,
                fileNamePrefix=f"{scene_id}_ST_B10", scale=SCALE_LANDSAT,
                crs="EPSG:4326", region=aoi, maxPixels=1e13,
                fileFormat="GeoTIFF",
            )

            # 2) produk ter-mask QA_PIXEL + band QA untuk audit
            t_masked = t_qa = None
            if masked:
                masked_st, qa_pixel, mask_summary, _coll = build_masked_landsat_image(
                    gee_id, aoi)
                t_masked = ee.batch.Export.image.toDrive(
                    image=masked_st, description=f"{desc}_MASKED", folder=DRIVE_FOLDER,
                    fileNamePrefix=f"{scene_id}_ST_B10_masked", scale=SCALE_LANDSAT,
                    crs="EPSG:4326", region=aoi, maxPixels=1e13,
                    fileFormat="GeoTIFF",
                )
                t_qa = ee.batch.Export.image.toDrive(
                    image=qa_pixel, description=f"{desc}_QA", folder=DRIVE_FOLDER,
                    fileNamePrefix=f"{scene_id}_QA_PIXEL", scale=SCALE_LANDSAT,
                    crs="EPSG:4326", region=aoi, maxPixels=1e13,
                    fileFormat="GeoTIFF",
                )
                report["qa_rules"]["gee_expression_used"] = mask_summary["expression"]

            for t in (t_raw, t_masked, t_qa):
                if t is not None:
                    t.start()
                    time.sleep(2)
            task_ids = {"raw": t_raw.id,
                        "masked": t_masked.id if t_masked is not None else None,
                        "qa": t_qa.id if t_qa is not None else None}
            report["type"] = "landsat"
            report["tasks"] = task_ids
            print(f"   Started: raw={task_ids['raw']} masked={task_ids['masked']} "
                  f"qa={task_ids['qa']}")

            tasks.append(report)
            with open(CLOUD_REPORT_DIR / f"{scene_id}_cloud_export.json", "w",
                      encoding="utf-8") as f:
                json.dump(report, f, indent=2)

        except Exception as e:
            print(f"  FAIL: {e}")
            report["error"] = str(e)
            tasks.append(report)

    # ringkasan QC
    summary_path = CLOUD_QC_DIR / "ge_export_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"n_scenes": len(tasks), "dry_run": bool(dry_run),
                   "mask_bitmask": gee_qa_mask_summary()["bitmask"],
                   "scenes": tasks}, f, indent=2)
    print(f"Ringkasan QC: {summary_path}")
    return tasks


# --------------------------------------------------------------------------- #
#  Export ERA5
# --------------------------------------------------------------------------- #

def export_era5(scenes: List[dict]) -> List[dict]:
    """Export ERA5-Land surface temperature untuk setiap tanggal unik."""
    aoi = _java_aoi()
    dates = sorted(set(s["date"] for s in scenes))
    tasks = []

    for i, date in enumerate(dates, 1):
        desc = f"ERA5_{date.replace('-', '')}"
        filename = f"{date}_era5_lst.tif"

        print(f"[{i}/{len(dates)}] Export ERA5: {date}")

        try:
            era5_img = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY") \
                .filterDate(date + "T00:00:00", date + "T23:59:59") \
                .select("temperature_2m") \
                .first()

            if era5_img is None:
                print(f"  SKIP: ERA5 tidak tersedia untuk {date}")
                continue

            clipped = era5_img.clip(aoi)

            task = ee.batch.Export.image.toDrive(
                image=clipped,
                description=desc,
                folder=DRIVE_FOLDER,
                fileNamePrefix=f"{date}_era5_lst",
                scale=SCALE_ERA5,
                crs="EPSG:4326",
                region=aoi,
                maxPixels=1e10,
                fileFormat="GeoTIFF",
            )
            task.start()
            task_id = task.id
            print(f"  Started: task_id={task_id}")

            tasks.append({
                "task_id": task_id,
                "date": date,
                "type": "era5",
                "filename": filename,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            time.sleep(2)

        except Exception as e:
            print(f"  FAIL: {e}")
            tasks.append({
                "date": date,
                "type": "era5",
                "error": str(e),
            })

    return tasks


# --------------------------------------------------------------------------- #
#  Cek status export
# --------------------------------------------------------------------------- #

def check_status():
    """Cek status semua task ekspor, memakai ID task yang tersimpan di registry.

    Bug lama: fungsi ini menebak nama task dari `type`, padahal registry tidak
    menyimpan `type` dan satu scene menghasilkan TIGA task (raw/masked/qa),
    sehingga semua scene selalu tampil "task tidak ditemukan" walau task jalan.
    """
    if not TASKS_JSON.exists():
        print("Belum ada task export. Jalankan export dulu.")
        return

    entri = json.loads(TASKS_JSON.read_text())
    print(f"Total entri di registry: {len(entri)}\n")

    info = {}
    for t in ee.batch.Task.list():
        st = t.status()
        info[t.id] = st

    nama = {"raw": "ST_B10", "masked": "ST_B10_masked", "qa": "QA_PIXEL"}
    hitung = {"COMPLETED": 0, "RUNNING": 0, "READY": 0, "FAILED": 0, "CANCELLED": 0}

    for e in entri:
        sid = e.get("scene_id") or e.get("date") or "?"
        ids = e.get("tasks") or {}
        if not ids:
            print(f"  ???    {sid}: registry tidak menyimpan ID task")
            continue
        potong = []
        for k in ("raw", "masked", "qa"):
            tid = ids.get(k)
            if not tid:
                continue
            st = info.get(tid)
            if st is None:
                potong.append(f"{nama[k]}=TIDAK_ADA")
                continue
            state = st.get("state", "?")
            hitung[state] = hitung.get(state, 0) + 1
            teks = f"{nama[k]}={state}"
            if state == "FAILED":
                pesan = (st.get("error_message") or "?")[:60]
                teks += f" ({pesan})"
            potong.append(teks)
        print(f"  {sid}: " + " · ".join(potong))

    print("\nRingkasan: %d selesai, %d jalan, %d antre, %d gagal, %d dibatalkan"
          % (hitung["COMPLETED"], hitung["RUNNING"], hitung["READY"],
             hitung["FAILED"], hitung["CANCELLED"]))
    print(f"Folder Drive: {DRIVE_FOLDER}")
    if hitung["COMPLETED"]:
        print("\nUnduh: python backend/scripts/download_from_drive.py "
              "(atau buka Drive → folder %s)" % DRIVE_FOLDER)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Export data Pulau Jawa ke Google Drive via GEE")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--landsat", action="store_true", help="Export hanya Landsat")
    group.add_argument("--era5", action="store_true", help="Export hanya ERA5")
    group.add_argument("--status", action="store_true", help="Cek status export")
    parser.add_argument("--no-masked", action="store_true",
                        help="Jangan ekspor produk ter-mask QA_PIXEL (hanya mentah)")
    parser.add_argument("--skip-exported", action="store_true",
                        help="Lewati scene yang sudah punya entri di registry (hindari task ganda).")
    parser.add_argument("--scene", default=None,
                        help="Hanya scene yang ID-nya mengandung teks ini (mis. LC91230642023136).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Batasi jumlah scene (0 = semua). Untuk uji pilot, pakai 1.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Susun laporan + rencana task tanpa menjalankan task GEE "
                             "(tidak butuh kuota ekspor, berguna untuk audit)")
    args = parser.parse_args()

    print("=" * 60)
    print("Export Data Pulau Jawa ke Google Drive via GEE")
    print("=" * 60)

    if args.status:
        ee.Initialize(project=PROJECT_ID)
        check_status()
        return

    if args.dry_run:
        print("[dry-run] tidak menjalankan task ekspor; hanya menyusun laporan")
        scenes = json.loads(SCENES_JSON.read_text()) if SCENES_JSON.exists() else []
        if args.scene:
            scenes = [s for s in scenes
                      if args.scene in (s.get("scene_id") or s.get("id") or "")]
        if args.limit:
            scenes = scenes[:args.limit]
        export_landsat(scenes, masked=not args.no_masked, dry_run=True)
        return

    ee.Initialize(project=PROJECT_ID)
    print(f"Project: {PROJECT_ID}")
    print(f"Drive folder: {DRIVE_FOLDER}")
    print(f"AOI: 105.0–115.0 lon, -9.0 to -5.4 lat")

    if not SCENES_JSON.exists():
        print(f"ERROR: {SCENES_JSON} tidak ditemukan.")
        sys.exit(1)

    scenes = json.loads(SCENES_JSON.read_text())
    if args.scene:
        scenes = [s for s in scenes
                  if args.scene in (s.get("scene_id") or s.get("id") or "")]
        print(f"[--scene {args.scene}] {len(scenes)} scene cocok")
    if args.skip_exported and TASKS_JSON.exists():
        try:
            sudah = {e.get("scene_id") for e in json.loads(TASKS_JSON.read_text())}
        except Exception:
            sudah = set()
        sebelum = len(scenes)
        scenes = [s for s in scenes
                  if (s.get("scene_id") or s.get("id")) not in sudah]
        print(f"[--skip-exported] {sebelum - len(scenes)} scene dilewati, "
              f"{len(scenes)} akan diekspor")
    if args.limit:
        scenes = scenes[:args.limit]
        print(f"[--limit {args.limit}] hanya scene pertama dipakai")
    print(f"Scene terpilih: {len(scenes)}")
    print()

    all_tasks = []

    if args.landsat or (not args.era5 and not args.status):
        print("--- Landsat 9 Thermal (ST_B10) ---")
        ls_tasks = export_landsat(scenes, masked=not args.no_masked,
                                  dry_run=args.dry_run)
        all_tasks.extend(ls_tasks)

    if args.era5 or (not args.landsat and not args.status):
        print("\n--- ERA5-Land Surface Temperature ---")
        era5_tasks = export_era5(scenes)
        all_tasks.extend(era5_tasks)

    # Simpan task list
    TASKS_JSON.parent.mkdir(parents=True, exist_ok=True)
    TASKS_JSON.write_text(json.dumps(all_tasks, indent=2))
    print(f"\nTask list disimpan: {TASKS_JSON}")
    print(f"Total tasks: {len(all_tasks)}")
    print(f"\nCek status: python backend/scripts/export_java_gee.py --status")
    print(f"Drive folder: {DRIVE_FOLDER}")
    print("\nSetelah task COMPLETED, download dari Google Drive:")
    print(f"  https://drive.google.com/drive/folders (cari folder {DRIVE_FOLDER})")
    print("Atau pakai gdown untuk download otomatis.")


if __name__ == "__main__":
    main()
