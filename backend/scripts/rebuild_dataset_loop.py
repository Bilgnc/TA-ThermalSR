"""Driver rebuild dataset per-scene (tahan banting).

Kenapa ada: menjalankan `preprocess_java_patches.py` untuk 20 scene sekaligus
gampang mati di tengah (OOM/berkas aneh), dan begitu mati semua scene sesudahnya
tidak diproses serta ringkasannya tidak pernah ditulis. Driver ini:
  * memproses SATU scene per proses Python (memori dilepas tiap scene),
  * melewati scene yang patch HR-nya sudah ada (resume),
  * mencatat log per scene ke outputs/logs/rebuild/<scene>.log,
  * melanjutkan walau satu scene gagal, lalu melaporkan daftar gagal
    dengan exit code 1 di akhir (agar CI/server tahu).

Usage:
    .venv\\Scripts\\python.exe backend/scripts/rebuild_dataset_loop.py
    .venv\\Scripts\\python.exe backend/scripts/rebuild_dataset_loop.py --lr-mode bicubic --out dataset/processed/patches_bicubic
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(ROOT, "backend", "scripts", "preprocess_java_patches.py")
RAW = os.path.join(ROOT, "dataset", "raw", "landsat_java")


def scene_done(out_root: str, scene: str) -> bool:
    """Scene dianggap selesai bila patch HR-nya ada di split mana pun."""
    for split in ("train", "val", "test"):
        if glob.glob(os.path.join(out_root, split, "hr", f"{scene}_r*.npy")):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild dataset per scene")
    ap.add_argument("--out", default=os.path.join("dataset", "processed", "patches_bicubic"))
    ap.add_argument("--lr-mode", default="bicubic", choices=["bicubic", "subsample"])
    ap.add_argument("--limit", type=int, default=0, help="0 = semua scene")
    ap.add_argument("--force", action="store_true", help="proses ulang meski sudah ada")
    args = ap.parse_args()

    out_root = os.path.join(ROOT, args.out)
    log_dir = os.path.join(ROOT, "outputs", "logs", "rebuild")
    os.makedirs(log_dir, exist_ok=True)

    scenes = sorted(os.path.basename(p).replace("_ST_B10.tif", "")
                    for p in glob.glob(os.path.join(RAW, "*_ST_B10.tif")))
    if args.limit:
        scenes = scenes[:args.limit]

    selesai, dilewati, gagal = [], [], []
    t0 = time.time()
    for i, scene in enumerate(scenes, 1):
        if not args.force and scene_done(out_root, scene):
            dilewati.append(scene)
            print(f"[{i}/{len(scenes)}] LEWATI (sudah ada): {scene}")
            continue
        log = os.path.join(log_dir, f"{scene}.log")
        env = {**os.environ, "TA_LR_MODE": args.lr_mode,
               "TA_OUTPUT_DIR": out_root, "TA_ONLY_SCENE": scene}
        print(f"[{i}/{len(scenes)}] proses: {scene} ...", flush=True)
        ts = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            res = subprocess.run([sys.executable, SCRIPT], cwd=ROOT, env=env,
                                 stdout=fh, stderr=subprocess.STDOUT)
        dur = time.time() - ts
        if res.returncode == 0:
            selesai.append(scene)
            print(f"      OK ({dur:.0f}s) log: {os.path.relpath(log, ROOT)}")
        else:
            gagal.append(scene)
            ekor = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-3:]
            print(f"      GAGAL ({dur:.0f}s) -> {os.path.relpath(log, ROOT)}")
            for baris in ekor:
                print(f"        {baris}")

    print("\n" + "=" * 60)
    print(f"SELESAI {len(selesai)} · dilewati {len(dilewati)} · GAGAL {len(gagal)}"
          f" · total {time.time() - t0:.0f}s")
    if gagal:
        print("Scene gagal (periksa log-nya):")
        for s in gagal:
            print(f"  - {s}")
        print("\nJalankan ulang perintah yang sama untuk melanjutkan (scene selesai dilewati).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())