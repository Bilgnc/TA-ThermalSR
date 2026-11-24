"""Split dataset into train/val/test and populate manifest."""
import os
import glob
import random
import csv
from pathlib import Path


def split_dataset(data_dir: str, train_ratio: float = 0.7,
                  val_ratio: float = 0.15, test_ratio: float = 0.15,
                  seed: int = 42):
    """Split tiles into train/val/test and create manifest.

    Args:
        data_dir: Directory containing .npy tiles
        train_ratio: Training split ratio
        val_ratio: Validation split ratio
        test_ratio: Test split ratio
        seed: Random seed for reproducibility
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    tiles = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    print(f"Found {len(tiles)} tiles")

    random.seed(seed)
    random.shuffle(tiles)

    n = len(tiles)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_tiles = tiles[:n_train]
    val_tiles = tiles[n_train:n_train + n_val]
    test_tiles = tiles[n_train + n_val:]

    print(f"Split: train={len(train_tiles)}, val={len(val_tiles)}, test={len(test_tiles)}")

    # Create manifest
    manifest_path = "data/metadata/dataset_manifest.csv"
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)

    with open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id", "scene_id", "date", "lat", "lon",
            "landsat_source", "era5_source", "preprocessing_version",
            "split", "quality_flag", "notes"
        ])

        for i, tile_path in enumerate(tiles):
            tile_name = Path(tile_path).stem
            if tile_path in train_tiles:
                split = "train"
            elif tile_path in val_tiles:
                split = "validation"
            else:
                split = "test"

            writer.writerow([
                tile_name,
                f"SYNTHETIC_{tile_name}",
                "2023-04-15",  # Placeholder date
                "-7.5",  # Java latitude placeholder
                "110.2",  # Java longitude placeholder
                "SYNTHETIC_THERMAL",
                "N/A",  # ERA5 not yet integrated
                "v1.0",
                split,
                "SYNTHETIC",
                f"Synthetic tile for pipeline testing"
            ])

    print(f"Manifest created: {manifest_path}")
    return train_tiles, val_tiles, test_tiles


if __name__ == "__main__":
    train, val, test = split_dataset("dataset/raw/landsat_thermal")
    print(f"\nPhase 1 - Data Foundation complete")
    print(f"  Train: {len(train)} tiles")
    print(f"  Val:   {len(val)} tiles")
    print(f"  Test:  {len(test)} tiles")
