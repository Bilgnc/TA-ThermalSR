#!/usr/bin/env python3
"""Rapikan tampilan Graph View vault Obsidian (Anthel) — idempoten, bisa diulang.

Kenapa perlu: graph view vault ini menampilkan SEMUA .md tanpa pembeda, dan
~45 note log training otomatis (`Training_test_config_*.md`) tampil sama
pentingnya dengan note inti seperti 🏠 HOME atau Status Dashboard, sehingga
grafnya terlihat seperti gumpalan.

Skrip ini menulis `.obsidian/graph.json`:
  * colorGroups per folder (hub kuning, referensi biru, hasil hijau, log abu-abu)
  * group "Log smoke (test_config)" (ungu) supaya mudah dipisah
  * filter default menyembunyikan log smoke test_config (bukan eksperimen riil)
  * showOrphans = false + showArrow = false + force yang lebih rapat

PENTING: Obsidian menulis ulang file ini saat app menutup/mengubah setelan.
Jalankan skrip saat Obsidian SUDAH TERTUTUP, lalu buka Obsidian lagi.
Ulangi kapan pun tampilan grafiknya kembali berantakan.

Pemakaian:
  python scripts/obsidian_graph_tidy.py                 # vault = G:\\TA\\Anthel
  python scripts/obsidian_graph_tidy.py --vault "G:/TA/Anthel"
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time

COLOR_GROUPS = [
    {"query": "path:\"Obsidian/00_Index\"", "color": {"a": 1, "rgb": 16007990}},   # hub — merah
    {"query": "path:\"Obsidian/11_References\"", "color": {"a": 1, "rgb": 2201331}},  # referensi — biru
    {"query": "path:\"Obsidian/09_Results\"", "color": {"a": 1, "rgb": 4766329}},   # hasil — hijau
    {"query": "path:\"Obsidian/07_Dataset_Methodology\"", "color": {"a": 1, "rgb": 14831810}},  # metodologi — oranye
    {"query": "path:\"Obsidian/10_Paper\"", "color": {"a": 1, "rgb": 11159683}},    # paper — ungu
    {"query": "path:\"Obsidian/08_Experiments\"", "color": {"a": 1, "rgb": 9998722}},  # eksperimen — abu terang
    {"query": "path:\"Obsidian/99_Meetings\"", "color": {"a": 1, "rgb": 16758839}},  # meeting — pink
    {"query": "path:\"Obsidian\"", "color": {"a": 1, "rgb": 10066329}},             # sisa vault — abu
    {"query": "path:\"docs\"", "color": {"a": 1, "rgb": 4087714}},                  # dokumen teknis — teal
    {"query": "path:\"TA_Meet\"", "color": {"a": 1, "rgb": 16758839}},
]

SETTINGS = {
    "collapse-filter": False,
    "search": '-file:"Training_test_config" -path:"_pdf_extract"',
    "showTags": False,
    "showAttachments": False,
    "hideUnresolved": False,
    "showOrphans": False,
    "collapse-color-groups": False,
    "colorGroups": COLOR_GROUPS,
    "collapse-display": True,
    "showArrow": False,
    "textFadeMultiplier": 0,
    "nodeSizeMultiplier": 1,
    "lineSizeMultiplier": 1,
    "collapse-forces": False,
    # Bentuk bulat & rapat: tarikan ke pusat kuat, tolakan & jarak tautan kecil
    # supaya graf mengumpul jadi satu bola padat, bukan menyebar seperti awan.
    "centerStrength": 0.95,
    "repelStrength": 8,
    "linkStrength": 1,
    "linkDistance": 110,
    "scale": 0.8,
    "close": True,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vault", default="G:/TA/Anthel")
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    target = pathlib.Path(args.vault) / ".obsidian" / "graph.json"
    if not target.parent.is_dir():
        print(f"error: {target.parent} tidak ada (bukan folder vault Obsidian?)")
        return 1

    old = target.read_text(encoding="utf-8") if target.exists() else "{}"
    if not args.no_backup and target.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup = target.with_name(f"graph.json.bak-{stamp}")
        shutil.copy2(target, backup)
        print(f"backup  : {backup.name}")

    merged = dict(SETTINGS)
    try:
        existing = json.loads(old)
        # pertahankan kunci lain yang mungkin ditulis Obsidian (mis. zoom terakhir)
        for k, v in existing.items():
            if k not in SETTINGS and k != "scale":
                merged[k] = v
    except json.JSONDecodeError:
        print("peringatan: graph.json lama bukan JSON valid, ditulis ulang bersih")

    target.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"ditulis : {target}")
    print(f"          {len(COLOR_GROUPS)} color group, filter default menyembunyikan log smoke test_config")
    print("catatan : Obsidian menimpa file ini saat app menutup, jadi jalankan saat app TERTUTUP.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())