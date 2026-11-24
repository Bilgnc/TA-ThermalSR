"""Train the main super-resolution model."""
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.dataset import ThermalSRDataset
from src.models.super_resolution import get_model
from src.training.trainer import train_model


def main():
    """Train main SR model on synthetic data."""
    # Config
    scale = 4
    batch_size = 8
    epochs = 50
    lr = 1e-4
    checkpoint_dir = "results/checkpoints/exp_001"
    config_path = "configs/exp_001.yaml"

    # Dataset
    train_ds = ThermalSRDataset("data/raw/landsat_thermal", scale=scale)
    # Split manually (first 70 train, next 15 val based on manifest)
    train_ds.hr_files = train_ds.hr_files[:70]
    val_ds = ThermalSRDataset("data/raw/landsat_thermal", scale=scale)
    val_ds.hr_files = val_ds.hr_files[70:85]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    # Model
    model = get_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = train_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        checkpoint_dir=checkpoint_dir,
        config_path=config_path,
    )

    # Save final
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(checkpoint_dir, "final_model.pth"))
    print(f"\nTraining complete. Model saved to {checkpoint_dir}/final_model.pth")


if __name__ == "__main__":
    main()
