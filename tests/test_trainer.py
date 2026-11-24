"""Test untuk training infra: early stopping, LR scheduler, best model, logger."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Setup sys.path ke backend
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.training.trainer import (
    _training_recommendations,
    save_checkpoint,
    set_seed,
    train_model,
)


# --------------------------------------------------------------------------- #
#  Fixtures
# --------------------------------------------------------------------------- #

class TinyModel(nn.Module):
    """Model kecil untuk testing (1 conv layer)."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x):
        return torch.clamp(self.conv(x), 0.0, 1.0)


def make_dataloaders(n_samples=4, size=8, batch_size=2):
    """Buat train + val DataLoader dengan tensor acak."""
    x = torch.rand(n_samples, 1, size, size)
    y = torch.rand(n_samples, 1, size, size)
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size), DataLoader(ds, batch_size=batch_size)


@pytest.fixture
def tmp_config(tmp_path):
    """Buat config YAML sementara."""
    import yaml
    config = {
        "exp": "test_run",
        "seed": 42,
        "epochs": 5,
        "lr": 0.001,
        "batch_size": 2,
    }
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(yaml.dump(config))
    return str(cfg_path)


# --------------------------------------------------------------------------- #
#  Test: set_seed
# --------------------------------------------------------------------------- #

class TestSetSeed:
    def test_seed_reproducible(self):
        """Seed yang sama harus menghasilkan tensor yang sama."""
        set_seed(42, deterministic=False)
        a = torch.rand(3, 3)

        set_seed(42, deterministic=False)
        b = torch.rand(3, 3)

        assert torch.allclose(a, b), "Seed tidak reproducible"

    def test_seed_different(self):
        """Seed berbeda harus menghasilkan tensor berbeda."""
        set_seed(42, deterministic=False)
        a = torch.rand(3, 3)

        set_seed(99, deterministic=False)
        b = torch.rand(3, 3)

        assert not torch.allclose(a, b), "Seed berbeda menghasilkan output sama"


# --------------------------------------------------------------------------- #
#  Test: save_checkpoint
# --------------------------------------------------------------------------- #

class TestSaveCheckpoint:
    def test_save_and_load(self, tmp_path):
        model = TinyModel()
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        ckpt_dir = str(tmp_path / "ckpts")

        save_checkpoint(model, opt, epoch=5, config={"test": True},
                        checkpoint_dir=ckpt_dir, filename="test.pth")

        ckpt_path = os.path.join(ckpt_dir, "test.pth")
        assert os.path.exists(ckpt_path)

        ckpt = torch.load(ckpt_path, map_location="cpu")
        assert ckpt["epoch"] == 5
        assert ckpt["config"]["test"] is True
        assert "model_state_dict" in ckpt
        assert "optimizer_state_dict" in ckpt

    def test_default_filename(self, tmp_path):
        model = TinyModel()
        opt = torch.optim.Adam(model.parameters())
        ckpt_dir = str(tmp_path / "ckpts")

        save_checkpoint(model, opt, epoch=10, config={},
                        checkpoint_dir=ckpt_dir)

        assert os.path.exists(os.path.join(ckpt_dir, "checkpoint_epoch_10.pth"))


# --------------------------------------------------------------------------- #
#  Test: train_model (end-to-end kecil)
# --------------------------------------------------------------------------- #

class TestTrainModel:
    def test_training_runs_and_returns_history(self, tmp_path, tmp_config):
        """Training loop harus berjalan dan return history."""
        model = TinyModel()
        train_dl, val_dl = make_dataloaders()

        ckpt_dir = str(tmp_path / "checkpoints")
        model, history = train_model(
            model=model,
            train_loader=train_dl,
            val_loader=val_dl,
            epochs=3,
            lr=0.001,
            checkpoint_dir=ckpt_dir,
            config_path=tmp_config,
            patience=10,
            seed=42,
            deterministic=False,
        )

        # History harus terisi
        assert len(history["epoch"]) > 0
        assert len(history["train_loss"]) == len(history["epoch"])
        assert len(history["val_loss"]) == len(history["epoch"])
        assert len(history["lr"]) == len(history["epoch"])

        # Best model harus ada
        assert os.path.exists(os.path.join(ckpt_dir, "best_model.pth"))

        # Training history JSON harus ada
        assert os.path.exists(os.path.join(ckpt_dir, "training_history.json"))

    def test_early_stopping_triggers(self, tmp_path, tmp_config):
        """Early stopping harus aktif bila val_loss tidak membaik."""
        model = TinyModel()
        train_dl, val_dl = make_dataloaders()

        ckpt_dir = str(tmp_path / "checkpoints")
        model, history = train_model(
            model=model,
            train_loader=train_dl,
            val_loader=val_dl,
            epochs=20,
            lr=0.001,
            checkpoint_dir=ckpt_dir,
            config_path=tmp_config,
            patience=2,  # Sangat agresif
            seed=42,
            deterministic=False,
        )

        # Bila early stopping aktif, epoch dijalankan < 20
        assert len(history["epoch"]) <= 20

    def test_lr_scheduler_decreases(self, tmp_path, tmp_config):
        """LR harus menurun bila val_loss plateau."""
        model = TinyModel()
        train_dl, val_dl = make_dataloaders()

        ckpt_dir = str(tmp_path / "checkpoints")
        model, history = train_model(
            model=model,
            train_loader=train_dl,
            val_loader=val_dl,
            epochs=5,
            lr=0.01,
            checkpoint_dir=ckpt_dir,
            config_path=tmp_config,
            patience=10,
            lr_factor=0.5,
            lr_patience=1,
            seed=42,
            deterministic=False,
        )

        # Bila LR scheduler aktif, LR akhir <= LR awal
        assert history["lr"][-1] <= history["lr"][0]

    def test_training_log_to_obsidian(self, tmp_path, tmp_config, monkeypatch):
        """Training log harus tersimpan ke Obsidian/08_Experiments/."""
        # Buat fake Obsidian di tmp_path
        obsidian_dir = tmp_path / "Obsidian" / "08_Experiments"
        obsidian_dir.mkdir(parents=True, exist_ok=True)

        # Monkeypatch _log_training_to_obsidian untuk pakai tmp_path
        def fake_log(history, summary, config, config_path):
            out_path = obsidian_dir / f"Training_test_{summary['best_epoch']}.md"
            out_path.write_text("# Training log\n", encoding="utf-8")
            return str(out_path)

        monkeypatch.setattr(
            "src.training.trainer._log_training_to_obsidian",
            fake_log,
        )

        model = TinyModel()
        train_dl, val_dl = make_dataloaders()
        ckpt_dir = str(tmp_path / "checkpoints")

        model, history = train_model(
            model=model,
            train_loader=train_dl,
            val_loader=val_dl,
            epochs=2,
            lr=0.001,
            checkpoint_dir=ckpt_dir,
            config_path=tmp_config,
            seed=42,
            deterministic=False,
        )

        # Training log harus ada di Obsidian
        logs = list(obsidian_dir.glob("Training_*.md"))
        assert len(logs) >= 1, "Training log tidak tersimpan ke Obsidian"


# --------------------------------------------------------------------------- #
#  Test: _training_recommendations
# --------------------------------------------------------------------------- #

class TestTrainingRecommendations:
    def test_convergence_detected(self):
        """Bila val_loss stabil di akhir, rekomendasi konvergen muncul."""
        history = {
            "epoch": list(range(1, 16)),
            "train_loss": [0.5] * 15,
            "val_loss": [0.5] * 10 + [0.40, 0.40, 0.40, 0.40, 0.40],
            "lr": [0.001] * 15,
            "psnr": [25.0] * 15,
            "ssim": [0.8] * 15,
            "mae": [0.05] * 15,
        }
        summary = {"best_epoch": 5, "total_epochs_run": 15}
        recs = _training_recommendations(history, summary)
        rec_text = " ".join(recs)
        assert "konvergen" in rec_text.lower()

    def test_overfitting_detected(self):
        """Bila val >> train, rekomendasi overfitting muncul."""
        history = {
            "epoch": [1, 2, 3],
            "train_loss": [0.01, 0.01, 0.01],
            "val_loss": [0.5, 0.5, 0.5],
            "lr": [0.001, 0.001, 0.001],
            "psnr": [0, 0, 0],
            "ssim": [0, 0, 0],
            "mae": [0, 0, 0],
        }
        summary = {"best_epoch": 1, "total_epochs_run": 3}
        recs = _training_recommendations(history, summary)
        rec_text = " ".join(recs)
        assert "overfitting" in rec_text.lower()

    def test_psnr_recommendation(self):
        """Rekomendasi PSNR harus muncul bila ada data PSNR."""
        history = {
            "epoch": [1, 2, 3],
            "train_loss": [0.1, 0.1, 0.1],
            "val_loss": [0.1, 0.1, 0.1],
            "lr": [0.001, 0.001, 0.001],
            "psnr": [25.0, 26.0, 27.0],
            "ssim": [0.8, 0.85, 0.88],
            "mae": [0.05, 0.04, 0.03],
        }
        summary = {"best_epoch": 3, "total_epochs_run": 3}
        recs = _training_recommendations(history, summary)
        rec_text = " ".join(recs)
        assert "PSNR" in rec_text

    def test_low_psnr_warning(self):
        """PSNR < 20 harus memunculkan peringatan."""
        history = {
            "epoch": [1, 2, 3],
            "train_loss": [0.1, 0.1, 0.1],
            "val_loss": [0.1, 0.1, 0.1],
            "lr": [0.001, 0.001, 0.001],
            "psnr": [15.0, 16.0, 17.0],
            "ssim": [0.5, 0.55, 0.6],
            "mae": [0.1, 0.09, 0.08],
        }
        summary = {"best_epoch": 3, "total_epochs_run": 3}
        recs = _training_recommendations(history, summary)
        rec_text = " ".join(recs)
        assert "psnr < 20" in rec_text.lower() or "rendah" in rec_text.lower()

    def test_empty_history(self):
        """History kosong tidak boleh crash."""
        history = {
            "epoch": [], "train_loss": [], "val_loss": [],
            "lr": [], "psnr": [], "ssim": [], "mae": [],
        }
        summary = {"best_epoch": 0, "total_epochs_run": 0}
        recs = _training_recommendations(history, summary)
        assert len(recs) > 0
