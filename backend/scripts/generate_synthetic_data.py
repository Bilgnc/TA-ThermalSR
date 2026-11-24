"""Generate synthetic Landsat thermal data for Phase 1 testing."""
import os
import numpy as np
from pathlib import Path


def generate_synthetic_thermal_tiles(output_dir: str, num_tiles: int = 100,
                                     tile_size: tuple = (64, 64)):
    """Generate synthetic thermal image tiles for testing pipeline.

    Creates random thermal-like data (3-channel: SWIR, TIR, temperature).
    Range: [0, 1] (normalized).

    Args:
        output_dir: Directory to save tiles
        num_tiles: Number of synthetic tiles
        tile_size: (height, width)
    """
    os.makedirs(output_dir, exist_ok=True)

    np.random.seed(42)  # Reproducible

    for i in range(num_tiles):
        # Synthetic thermal (looks like gaussian blobs)
        h, w = tile_size
        tile = np.zeros((h, w, 3), dtype=np.float32)

        # Channel 1: SWIR-like (sparse high values)
        tile[:, :, 0] = np.random.rand(h, w) * 0.6
        blob = np.exp(-((np.arange(h)[:, None] - h/2)**2 +
                        (np.arange(w)[None, :] - w/2)**2) / (h*w/100))
        tile[:, :, 0] += blob * 0.4

        # Channel 2: TIR-like (more uniform)
        tile[:, :, 1] = np.random.rand(h, w) * 0.5 + 0.3

        # Channel 3: Temperature proxy (smooth)
        tile[:, :, 2] = np.random.rand(h, w) * 0.4 + 0.2

        tile = np.clip(tile, 0.0, 1.0).astype(np.float32)
        np.save(os.path.join(output_dir, f"tile_{i:04d}.npy"), tile)

    print(f"Generated {num_tiles} synthetic tiles in {output_dir}")


if __name__ == "__main__":
    generate_synthetic_thermal_tiles("dataset/raw/landsat_thermal", num_tiles=100)
