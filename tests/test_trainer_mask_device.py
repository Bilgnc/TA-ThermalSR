"""Uji integrasi: training benar-benar jalan saat dataset PUNYA mask.

Bug yang dijaga (2026-10-28): `train_model` meneruskan `batch["mask"]` apa adanya
ke `ThermalSRLoss`. Dataset mengembalikan mask di CPU, sedangkan prediksi/target
sudah di CUDA -> `RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cpu!`

Kenapa baru muncul sekarang: dataset lama (sebelum rebuild bicubic) **tidak punya**
folder `mask/`, sehingga `msk` selalu None dan jalur itu tidak pernah teruji.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAINER = os.path.join(ROOT, "backend", "src", "training", "trainer.py")


def test_kode_memindahkan_mask_ke_device_di_train_dan_val():
    src = open(TRAINER, encoding="utf-8").read()
    # dua tempat: loop train (msk) dan loop validasi (msk_v)
    assert re.search(r"msk = msk\.to\(device=device, dtype=torch\.float32\)", src), \
        "mask di loop train tidak dipindah ke device"
    assert re.search(r"msk_v = msk_v\.to\(device=device, dtype=torch\.float32\)", src), \
        "mask di loop validasi tidak dipindah ke device"


def _buat_dataset(root: str, split: str, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for sub in ("hr", "lr", "mask"):
        os.makedirs(os.path.join(root, split, sub), exist_ok=True)
    for i in range(n):
        nama = f"{split}_r{i:04d}c0000.npy"
        hr = (rng.random((96, 96)).astype(np.float32) * 40 + 10)   # 2D, seperti dataset asli
        lr = hr[::4, ::4].copy()
        m = np.ones((96, 96), dtype=np.uint8)
        m[:, :20] = 0                                  # ada area tidak valid
        np.save(os.path.join(root, split, "hr", nama), hr)
        np.save(os.path.join(root, split, "lr", nama), lr)
        np.save(os.path.join(root, split, "mask", nama), m)


@pytest.mark.slow
def test_cli_training_epoch_dengan_mask(tmp_path):
    """Jalankan CLI 1 epoch pada dataset kecil ber-mask: tidak boleh crash."""
    data = str(tmp_path / "patches")
    _buat_dataset(data, "train", 8)
    _buat_dataset(data, "val", 4, seed=1)
    ckpt = str(tmp_path / "ckpt")
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "backend", "scripts", "train_exp_001.py"),
         "--data-dir", data, "--epochs", "1", "--batch-size", "2",
         "--num-workers", "0", "--checkpoint-dir", ckpt, "--allow-overwrite"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-800:]
    assert "Training selesai" in res.stdout
    assert os.path.exists(os.path.join(ckpt, "best_model.pth"))