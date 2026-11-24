"""Pak dataset patch menjadi tiga array besar per split (hr, lr, mask).

Kenapa: melatih/mengevaluasi dataset ini membuka 56 ribu berkas `.npy` kecil.
Di mesin ini itu butuh 18-28 menit per kali muat (I/O + pemindaian antivirus),
padahal GPU hanya butuh ~2 ms/patch. Setelah dipak, satu split dibaca sebagai
berkas memmap berurutan (hitungan detik).

Output: <out>/<split>/{hr.npy,lr.npy,mask.npy,names.json}

    python backend/scripts/pack_dataset.py --src dataset/processed/patches_bicubic \
        --out dataset/processed/patches_bicubic_packed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

SPLITS = ("train", "val")


def pak_satu_split(src: str, out: str, split: str) -> dict:
    hr_dir = os.path.join(src, split, "hr")
    lr_dir = os.path.join(src, split, "lr")
    m_dir = os.path.join(src, split, "mask")
    if not os.path.isdir(hr_dir):
        raise SystemExit(f"tidak ada folder {hr_dir}")

    nama = sorted(f for f in os.listdir(hr_dir) if f.endswith(".npy"))
    # hanya patch lengkap (hr + lr + mask)
    lengkap = [n for n in nama
               if os.path.exists(os.path.join(lr_dir, n))
               and os.path.exists(os.path.join(m_dir, n))]
    if len(lengkap) != len(nama):
        print(f"[{split}] {len(nama) - len(lengkap)} patch tidak lengkap dilewati")

    contoh_hr = np.load(os.path.join(hr_dir, lengkap[0]))
    contoh_lr = np.load(os.path.join(lr_dir, lengkap[0]))
    h, w = contoh_hr.shape
    hl, wl = contoh_lr.shape
    n = len(lengkap)

    hr = np.empty((n, h, w), dtype=np.float32)
    lr = np.empty((n, hl, wl), dtype=np.float32)
    msk = np.empty((n, h, w), dtype=np.uint8)

    t0 = time.time()
    for i, nama_i in enumerate(lengkap):
        hr[i] = np.load(os.path.join(hr_dir, nama_i))
        lr[i] = np.load(os.path.join(lr_dir, nama_i))
        m = np.load(os.path.join(m_dir, nama_i))
        msk[i] = (m > 0.5).astype(np.uint8)
        if (i + 1) % 5000 == 0:
            print(f"  [{split}] {i + 1:,}/{n:,} ({time.time() - t0:.0f}s)", flush=True)

    tujuan = os.path.join(out, split)
    os.makedirs(tujuan, exist_ok=True)
    np.save(os.path.join(tujuan, "hr.npy"), hr)
    np.save(os.path.join(tujuan, "lr.npy"), lr)
    np.save(os.path.join(tujuan, "mask.npy"), msk)
    with open(os.path.join(tujuan, "names.json"), "w", encoding="utf-8") as f:
        json.dump(lengkap, f)

    # verifikasi: 5 patch acak harus identik dengan berkas aslinya
    rng = np.random.default_rng(0)
    cek = rng.choice(n, size=min(5, n), replace=False)
    for i in cek:
        asli = np.load(os.path.join(hr_dir, lengkap[i]))
        if not np.array_equal(hr[i], asli.astype(np.float32), equal_nan=True):
            raise SystemExit(f"VERIFIKASI GAGAL pada indeks {i} ({lengkap[i]})")

    info = {"split": split, "n": n, "shape_hr": [h, w], "shape_lr": [hl, wl],
            "mb": round((hr.nbytes + lr.nbytes + msk.nbytes) / 2**20, 1),
            "detik": round(time.time() - t0, 1), "verifikasi": "5 patch acak identik"}
    print(f"[{split}] {n:,} patch -> {info['mb']} MB dalam {info['detik']}s "
          f"(verifikasi 5 patch: OK)")
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/processed/patches_bicubic")
    ap.add_argument("--out", default="dataset/processed/patches_bicubic_packed")
    args = ap.parse_args()

    ringkas = [pak_satu_split(args.src, args.out, s) for s in SPLITS]
    with open(os.path.join(args.out, "pack_info.json"), "w", encoding="utf-8") as f:
        json.dump(ringkas, f, indent=2)
    print("\nSelesai. Total MB:", round(sum(r["mb"] for r in ringkas), 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())