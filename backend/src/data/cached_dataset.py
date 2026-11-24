"""PyTorch Dataset untuk training dari patch .npy yang sudah di-preprocess.

Lebih cepat dari JavaThermalSRDataset karena:
- Load file .npy kecil (96x96 float32 = 37KB) vs GeoTIFF 50MB
- Tidak perlu crop on-the-fly
- Tidak perlu resize ERA5 on-the-fly
"""
import os
import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CachedThermalSRDataset(Dataset):
    """Dataset untuk training dari patch .npy yang sudah di-preprocess.

    Struktur direktori:
        root_dir/
            split/           # train, val, test
                hr/          # *.npy (96x96 float32)
                lr/          # *.npy (24x24 float32)
                era5/        # *.npy (96x96 float32, optional)

    Args:
        root_dir: Root directory (e.g., "dataset/processed/patches")
        split: "train", "val", or "test"
        use_era5: Load ERA5 auxiliary patches (default True)
        normalize: Normalize to [0, 1] using temp_min/temp_max (default True)
        temp_min: Min temperature for normalization (default -10.0)
        temp_max: Max temperature for normalization (default 90.0)
        transform: Optional callable applied to dict
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        use_era5: bool = True,
        normalize: bool = True,
        temp_min: float = -10.0,
        temp_max: float = 90.0,
        transform=None,
    ):
        self.split = split
        self.use_era5 = use_era5
        self.normalize = normalize
        self.temp_min = temp_min
        self.temp_max = temp_max
        self.transform = transform

        # List patch files
        hr_dir = os.path.join(root_dir, split, "hr")
        lr_dir = os.path.join(root_dir, split, "lr")
        era5_dir = os.path.join(root_dir, split, "era5")
        mask_dir = os.path.join(root_dir, split, "mask")   # QA_PIXEL per patch

        hr_files = sorted(glob.glob(os.path.join(hr_dir, "*.npy")))
        lr_files = sorted(glob.glob(os.path.join(lr_dir, "*.npy")))

        # Match HR and LR by filename
        hr_names = {Path(f).stem: f for f in hr_files}
        lr_names = {Path(f).stem: f for f in lr_files}

        common = sorted(set(hr_names.keys()) & set(lr_names.keys()))

        self.patches = []
        for name in common:
            entry = {
                "name": name,
                "hr": hr_names[name],
                "lr": lr_names[name],
            }
            mask_file = os.path.join(mask_dir, f"{name}.npy")
            if os.path.exists(mask_file):
                entry["mask"] = mask_file
            if use_era5 and os.path.exists(era5_dir):
                era5_file = os.path.join(era5_dir, f"{name}.npy")
                if os.path.exists(era5_file):
                    entry["era5"] = era5_file
            self.patches.append(entry)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        entry = self.patches[idx]

        # Load patches
        hr = np.load(entry["hr"]).astype(np.float32)
        lr = np.load(entry["lr"]).astype(np.float32)

        # Mask valid (QA_PIXEL) — opsional; NaN di HR tetap NaN
        mask_path = entry.get("mask")
        mask = None
        if mask_path:
            mask = np.load(mask_path).astype(np.float32)[np.newaxis, ...]

        # Clip
        hr = np.clip(hr, self.temp_min, self.temp_max)
        lr = np.clip(lr, self.temp_min, self.temp_max)

        # Normalize to [0, 1]
        if self.normalize:
            hr = (hr - self.temp_min) / (self.temp_max - self.temp_min)
            lr = (lr - self.temp_min) / (self.temp_max - self.temp_min)

        # Add channel dimension: (1, H, W)
        hr_t = torch.from_numpy(hr[np.newaxis, ...])
        lr_t = torch.from_numpy(lr[np.newaxis, ...])

        result = {"lr": lr_t, "hr": hr_t}
        if mask is not None:
            result["mask"] = torch.from_numpy((mask > 0.5).astype(np.float32))

        # ERA5 auxiliary
        if self.use_era5 and "era5" in entry:
            era5 = np.load(entry["era5"]).astype(np.float32)
            era5 = np.clip(era5, self.temp_min, self.temp_max)
            if self.normalize:
                era5 = (era5 - self.temp_min) / (self.temp_max - self.temp_min)
            result["era5"] = torch.from_numpy(era5[np.newaxis, ...])

        if self.transform:
            result = self.transform(result)

        return result

    def get_patch_names(self) -> list[str]:
        """Return list of patch names for debugging."""
        return [p["name"] for p in self.patches]


class InMemoryPatchDataset(Dataset):
    """Versi RAM dari CachedThermalSRDataset.

    Memuat seluruh pasangan HR/LR ke memori sekali (train ≈1,4 GB, val ≈1,1 GB),
    lalu melayani batch tanpa I/O disk. Dipakai untuk training pembanding supaya
    kecepatan tidak bergantung pada beban disk mesin, dan supaya bisa memakai
    num_workers=0 (menghindari shared-memory DataLoader yang bisa gagal di
    Windows dengan error 1455 saat commit memori habis).
    """

    def __init__(self, root_dir: str, split: str = "train", normalize: bool = True,
                 temp_min: float = -10.0, temp_max: float = 100.0,
                 limit: int | None = None):
        base = CachedThermalSRDataset(root_dir, split=split, use_era5=False,
                                     normalize=False, temp_min=temp_min,
                                     temp_max=temp_max)
        names = [p["name"] for p in base.patches]
        if limit:
            names = names[:limit]
        hr_dir = os.path.join(root_dir, split, "hr")
        lr_dir = os.path.join(root_dir, split, "lr")

        self.names = names
        self.hr, self.lr = [], []
        for n in names:
            hraw = np.load(os.path.join(hr_dir, f"{n}.npy")).astype(np.float32)
            lraw = np.load(os.path.join(lr_dir, f"{n}.npy")).astype(np.float32)
            hraw = np.clip(hraw, temp_min, temp_max)
            lraw = np.clip(lraw, temp_min, temp_max)
            if normalize:
                hraw = (hraw - temp_min) / (temp_max - temp_min)
                lraw = (lraw - temp_min) / (temp_max - temp_min)
            self.hr.append(hraw)
            self.lr.append(lraw)
        # Mask QA_PIXEL (kalau ada) — ikut dimuat supaya loss bisa mengabaikan
        # piksel tidak valid; tanpa ini jalur --cache-ram diam-diam mengabaikan mask.
        mask_dir = os.path.join(root_dir, split, "mask")
        self.masks = []
        for n in names:
            mp = os.path.join(mask_dir, f"{n}.npy")
            self.masks.append(np.load(mp).astype(np.float32) if os.path.exists(mp) else None)
        if all(m is None for m in self.masks):
            self.masks = None
        self.nbytes = (sum(a.nbytes for a in self.hr) + sum(a.nbytes for a in self.lr)
                       + sum(0 if m is None else m.nbytes for m in (self.masks or [])))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        out = {"lr": torch.from_numpy(self.lr[idx])[None, ...],
               "hr": torch.from_numpy(self.hr[idx])[None, ...]}
        # Mask QA_PIXEL: tanpa ini, jalur --cache-ram mengabaikan mask sehingga
        # piksel awan (dan NaN di HR) ikut dihitung ke loss.
        if getattr(self, "masks", None) is not None and self.masks[idx] is not None:
            out["mask"] = torch.from_numpy(self.masks[idx])[None, ...]
        return out


class PackedPatchDataset(Dataset):
    """Versi memmap dari dataset yang sudah dipak `pack_dataset.py`.

    Membaca tiga berkas besar per split (hr/lr/mask) dengan mmap_mode='r':
    tidak ada 56 ribu pembukaan berkas kecil, dan RAM tidak dipaksa menampung
    seluruh dataset (halaman dimuat sesuai kebutuhan OS).
    """

    def __init__(self, root_dir: str, split: str = "train",
                 normalize: bool = True, temp_min: float = -10.0,
                 temp_max: float = 100.0):
        import json

        folder = os.path.join(root_dir, split)
        with open(os.path.join(folder, "names.json"), encoding="utf-8") as f:
            _nama = json.load(f)
        # names.json menyimpan nama berkas (dengan .npy); dataset disk memakai
        # stem tanpa ekstensi. Samakan supaya urutan & identitas patch cocok.
        self.names = [n[:-4] if n.endswith(".npy") else n for n in _nama]
        self.hr = np.load(os.path.join(folder, "hr.npy"), mmap_mode="r")
        self.lr = np.load(os.path.join(folder, "lr.npy"), mmap_mode="r")
        mask_path = os.path.join(folder, "mask.npy")
        self.masks = np.load(mask_path, mmap_mode="r") if os.path.exists(mask_path) else None
        self.normalize = normalize
        self.temp_min = temp_min
        self.temp_max = temp_max
        if len(self.names) != len(self.hr) or len(self.names) != len(self.lr):
            raise ValueError(f"{split}: jumlah nama {len(self.names)} != array "
                             f"hr {len(self.hr)} / lr {len(self.lr)}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        hr = np.array(self.hr[idx], dtype=np.float32)
        lr = np.array(self.lr[idx], dtype=np.float32)
        hr = np.clip(hr, self.temp_min, self.temp_max)
        lr = np.clip(lr, self.temp_min, self.temp_max)
        if self.normalize:
            hr = (hr - self.temp_min) / (self.temp_max - self.temp_min)
            lr = (lr - self.temp_min) / (self.temp_max - self.temp_min)
        out = {"lr": torch.from_numpy(lr[np.newaxis, ...]),
               "hr": torch.from_numpy(hr[np.newaxis, ...])}
        if self.masks is not None:
            m = np.array(self.masks[idx], dtype=np.float32)
            out["mask"] = torch.from_numpy(m[np.newaxis, ...])
        return out
