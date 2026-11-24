"""Agregasi ringkasan rebuild dari log per-scene (driver memproses 1 scene/proses,
sehingga `preprocessing_summary.json` hanya berisi scene terakhir).

Membaca `outputs/logs/rebuild/<scene>.log` (baris "Patches: N/M ...  Ts"),
menghitung jumlah patch nyata di dataset, lalu menulis
`<out>/preprocessing_summary_agg.json`.

Usage:
    .venv\\Scripts\\python.exe backend/scripts/aggregate_rebuild_summary.py
"""
from __future__ import annotations

import argparse
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POLA = re.compile(r"\[(\d+)/(\d+)\] (\S+_ST_B10\.tif)")
PATCH = re.compile(r"Patches: (\d+)/(\d+)")
SPLIT = re.compile(r"Split: (\w+)")
TGL = re.compile(r"Date: (\d{4}-\d{2}-\d{2})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("dataset", "processed", "patches_bicubic"))
    ap.add_argument("--logs", default=os.path.join("outputs", "logs", "rebuild"))
    args = ap.parse_args()

    out_root = os.path.join(ROOT, args.out)
    log_dir = os.path.join(ROOT, args.logs)

    scenes = []
    for nama in sorted(os.listdir(log_dir)):
        if not nama.endswith(".log"):
            continue
        t = open(os.path.join(log_dir, nama), encoding="utf-8", errors="replace").read()
        m_patch, m_split, m_tgl = PATCH.search(t), SPLIT.search(t), TGL.search(t)
        scene = nama[:-4]
        n_valid = int(m_patch.group(1)) if m_patch else None
        n_total = int(m_patch.group(2)) if m_patch else None
        scenes.append({
            "scene": scene + "_ST_B10.tif",
            "split": m_split.group(1) if m_split else None,
            "date": m_tgl.group(1) if m_tgl else None,
            "n_patches_total": n_total,
            "n_valid": n_valid,
            "error": "Traceback" in t,
        })

    # Scene yang ada di disk tapi tidak punya log (diproses run sebelumnya):
    # tetap dicatat supaya ringkasan tidak tampak "kurang scene".
    dikenal = {s["scene"].replace("_ST_B10.tif", "") for s in scenes}
    for split in ("train", "val", "test"):
        d = os.path.join(out_root, split, "hr")
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            nama = f.split("_r")[0]
            if nama not in dikenal:
                dikenal.add(nama)
                scenes.append({"scene": nama + "_ST_B10.tif", "split": split,
                               "date": None, "n_patches_total": None,
                               "n_valid": None, "error": False,
                               "catatan": "log tidak tersedia (diproses run sebelumnya)"})

    # jumlah patch yang benar-benar ada di disk (sumber kebenaran)
    disk = {}
    for split in ("train", "val", "test"):
        d = os.path.join(out_root, split, "hr")
        disk[split] = len(os.listdir(d)) if os.path.isdir(d) else 0

    per_split = {}
    for s in scenes:
        if s["split"]:
            per_split.setdefault(s["split"], []).append(s["scene"])

    agg = {
        "sumber": "dibuat oleh backend/scripts/aggregate_rebuild_summary.py",
        "catatan": ("driver memproses satu scene per proses; file ini menggabungkan "
                    "hasil semua scene. Jumlah patch dihitung dari isi folder hr/."),
        "patches_per_split": disk,
        "total_patches": sum(disk.values()),
        "scenes": scenes,
        "n_scenes": len(scenes),
        "scenes_tanpa_patch": [s["scene"] for s in scenes if s["n_valid"] == 0],
        "scenes_error": [s["scene"] for s in scenes if s["error"]],
    }
    out_path = os.path.join(out_root, "preprocessing_summary_agg.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    print(f"ringkasan: {os.path.relpath(out_path, ROOT)}")
    print(f"  scene  : {agg['n_scenes']} (tanpa patch: {len(agg['scenes_tanpa_patch'])}, "
          f"error: {len(agg['scenes_error'])})")
    for split, n in disk.items():
        print(f"  {split:<6}: {n:,} patch")
    print(f"  total  : {agg['total_patches']:,} patch")
    if agg["scenes_error"]:
        print("  PERIKSA log scene error:", agg["scenes_error"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())