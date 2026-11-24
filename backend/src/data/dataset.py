"""PyTorch Dataset for thermal image super-resolution."""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset


class ThermalSRDataset(Dataset):
    """Dataset that returns (LR, HR) pairs for thermal super-resolution.

    Expects directory structure:
        root_dir/
            hr/
                *.npy   (or *.png, *.tif)

    LR is generated on-the-fly via degradation (synthetic strategy).
    """

    def __init__(self, hr_dir: str, scale: int = 4, transform=None):
        """
        Args:
            hr_dir: Directory containing high-resolution images
            scale: Downscaling factor for LR generation
            transform: Optional callable applied to (LR, HR) tensors
        """
        self.hr_files = sorted(glob.glob(os.path.join(hr_dir, "*.npy")))
        if not self.hr_files:
            self.hr_files = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        if not self.hr_files:
            self.hr_files = sorted(glob.glob(os.path.join(hr_dir, "*.tif")))
        self.scale = scale
        self.transform = transform

    def __len__(self):
        return len(self.hr_files)

    def __getitem__(self, idx):
        # Load HR
        hr = np.load(self.hr_files[idx])  # HWC
        hr = hr.astype(np.float32)
        if hr.max() > 1.0:
            hr = hr / 255.0

        # Generate LR via degradation
        h, w = hr.shape[:2]
        lr_h, lr_w = max(1, h // self.scale), max(1, w // self.scale)
        from skimage.transform import resize
        lr = resize(hr, (lr_h, lr_w), anti_aliasing=True, preserve_range=True)
        # Restore 3-channel: (H, W, 3) from (H, W)
        lr = np.stack([lr]*3, axis=-1)
        lr = lr.astype(np.float32)

        # HWC -> CHW
        lr = np.transpose(lr, (2, 0, 1))
        hr = np.transpose(hr, (2, 0, 1))

        lr_t = torch.from_numpy(lr)
        hr_t = torch.from_numpy(hr)

        if self.transform:
            lr_t, hr_t = self.transform(lr_t, hr_t)

        return lr_t, hr_t
