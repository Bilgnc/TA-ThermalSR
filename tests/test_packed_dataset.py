"""Uji PackedPatchDataset setara dengan pembacaan .npy per berkas."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))


def _pak():
    return os.path.join(ROOT, "dataset", "processed", "patches_bicubic_packed")


pytestmark = pytest.mark.skipif(
    not os.path.isdir(_pak()), reason="dataset terpak belum dibuat (pack_dataset.py)"
)


def test_packed_sama_dengan_cached_pada_beberapa_patch():
    from src.data.cached_dataset import CachedThermalSRDataset, PackedPatchDataset

    asli = CachedThermalSRDataset(os.path.join(ROOT, "dataset", "processed", "patches_bicubic"),
                                  split="train", use_era5=False, normalize=True,
                                  temp_min=-10.0, temp_max=100.0)
    pak = PackedPatchDataset(_pak(), split="train", normalize=True,
                             temp_min=-10.0, temp_max=100.0)
    assert len(pak) == len(asli), "jumlah patch harus sama"
    assert pak.names == [p["name"] for p in asli.patches], "urutan nama harus sama"

    for idx in (0, 1, 7, 1234, len(pak) - 1):
        a, b = asli[idx], pak[idx]
        for kunci in ("lr", "hr", "mask"):
            if kunci not in a:
                continue
            x, y = a[kunci].numpy(), b[kunci].numpy()
            assert x.shape == y.shape, f"{kunci} idx {idx}: bentuk beda"
            assert np.array_equal(x, y, equal_nan=True), f"{kunci} idx {idx}: nilai beda"


def test_packed_tidak_menyalin_seluruh_array_ke_ram():
    """Array harus memmap (mode 'r'), bukan hasil np.load penuh."""
    from src.data.cached_dataset import PackedPatchDataset

    pak = PackedPatchDataset(_pak(), split="val", normalize=True)
    assert getattr(pak.hr, "_mmap", None) is not None, "hr harus mmap"
    assert getattr(pak.lr, "_mmap", None) is not None, "lr harus mmap"