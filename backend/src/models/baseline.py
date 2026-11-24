"""Baseline interpolation methods (non-deep-learning) for comparison."""
import numpy as np
from skimage.transform import resize


def nearest_neighbor_baseline(lr_img: np.ndarray, target_size: tuple) -> np.ndarray:
    """Nearest-neighbor upscaling baseline.

    Args:
        lr_img: Low-resolution image (H, W, C)
        target_size: (height, width)

    Returns:
        Upscaled image (target_size, C)
    """
    out = resize(lr_img, target_size, order=0, preserve_range=True,
                 anti_aliasing=False)
    return out.astype(np.float32)


def bicubic_baseline(lr_img: np.ndarray, target_size: tuple) -> np.ndarray:
    """Bicubic upscaling baseline.

    Args:
        lr_img: Low-resolution image (H, W, C)
        target_size: (height, width)

    Returns:
        Upscaled image (target_size, C)
    """
    out = resize(lr_img, target_size, order=3, preserve_range=True,
                 anti_aliasing=False)
    return out.astype(np.float32)
