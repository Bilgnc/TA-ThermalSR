"""Test untuk experiment_tracker: log eksperimen + comparison table."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.utils.experiment_tracker import (
    ExperimentRecord,
    generate_comparison_table,
    list_experiments,
    log_experiment,
    log_experiment_from_history,
)


# --------------------------------------------------------------------------- #
#  Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def tmp_obsidian(monkeypatch, tmp_path):
    """Patch _obsidian_dir untuk pakai tmp_path."""
    obs_dir = tmp_path / "Obsidian" / "08_Experiments"
    obs_dir.mkdir(parents=True, exist_ok=True)

    import src.utils.experiment_tracker as et_mod
    monkeypatch.setattr(et_mod, "_obsidian_dir", lambda: obs_dir)
    return obs_dir


# --------------------------------------------------------------------------- #
#  Test: log_experiment
# --------------------------------------------------------------------------- #

class TestLogExperiment:
    def test_creates_note(self, tmp_obsidian):
        """log_experiment harus membuat file note Obsidian."""
        path = log_experiment(
            experiment_id="exp_001",
            exp_type="training",
            config_name="exp_001",
            model_name="ResidualThermalSR",
            best_epoch=15,
            best_val_loss=0.0123,
            best_psnr=28.5,
            best_ssim=0.85,
            best_mae=0.03,
            total_epochs=30,
            duration_seconds=120.0,
            seed=42,
        )
        assert os.path.exists(path)
        content = Path(path).read_text(encoding="utf-8")
        assert "exp_001" in content
        assert "28.50" in content
        assert "0.8500" in content

    def test_creates_registry(self, tmp_obsidian):
        """log_experiment harus membuat registry JSON."""
        log_experiment(
            experiment_id="exp_002",
            exp_type="training",
            config_name="exp_001",
            model_name="ResidualThermalSR",
        )
        reg_path = tmp_obsidian / "experiment_registry.json"
        assert reg_path.exists()

        registry = json.loads(reg_path.read_text())
        assert len(registry) == 1
        assert registry[0]["experiment_id"] == "exp_002"

    def test_update_existing(self, tmp_obsidian):
        """ID yang sama harus update, bukan duplikat."""
        log_experiment(experiment_id="exp_003", exp_type="training",
                       config_name="cfg", model_name="m", best_psnr=25.0)
        log_experiment(experiment_id="exp_003", exp_type="training",
                       config_name="cfg", model_name="m", best_psnr=28.0)

        registry = list_experiments()
        assert len(registry) == 1
        assert registry[0]["best_psnr"] == 28.0


# --------------------------------------------------------------------------- #
#  Test: generate_comparison_table
# --------------------------------------------------------------------------- #

class TestGenerateComparisonTable:
    def test_table_with_data(self, tmp_obsidian):
        """Tabel harus berisi semua eksperimen dari registry."""
        log_experiment(experiment_id="exp_a", exp_type="training",
                       config_name="cfg", model_name="m",
                       best_psnr=25.0, best_ssim=0.80)
        log_experiment(experiment_id="exp_b", exp_type="training",
                       config_name="cfg", model_name="m",
                       best_psnr=30.0, best_ssim=0.90)

        path = generate_comparison_table()
        assert os.path.exists(path)

        content = Path(path).read_text(encoding="utf-8")
        assert "exp_a" in content
        assert "exp_b" in content
        assert "30.00" in content
        assert "25.00" in content

    def test_table_empty_registry(self, tmp_obsidian):
        """Registry kosong → pesan, bukan crash."""
        path = generate_comparison_table()
        assert "kosong" in path.lower() or "tidak ada" in path.lower()

    def test_sort_by_psnr(self, tmp_obsidian):
        """Sort by PSNR descending → PSNR tertinggi di atas."""
        log_experiment(experiment_id="low", exp_type="training",
                       config_name="c", model_name="m", best_psnr=20.0)
        log_experiment(experiment_id="high", exp_type="training",
                       config_name="c", model_name="m", best_psnr=35.0)

        path = generate_comparison_table(sort_by="best_psnr", descending=True)
        content = Path(path).read_text(encoding="utf-8")

        # "high" harus muncul sebelum "low"
        idx_high = content.find("high")
        idx_low = content.find("low")
        assert 0 <= idx_high < idx_low


# --------------------------------------------------------------------------- #
#  Test: log_experiment_from_history
# --------------------------------------------------------------------------- #

class TestLogFromHistory:
    def test_parse_history_json(self, tmp_obsidian, tmp_path):
        """Harus parse training_history.json dengan benar."""
        history = {
            "epoch": [1, 2, 3],
            "train_loss": [0.5, 0.3, 0.2],
            "val_loss": [0.6, 0.4, 0.3],
            "lr": [0.001, 0.001, 0.001],
            "psnr": [22.0, 25.0, 28.0],
            "ssim": [0.70, 0.80, 0.85],
            "mae": [0.08, 0.05, 0.03],
        }
        hist_path = tmp_path / "training_history.json"
        hist_path.write_text(json.dumps(history))

        path = log_experiment_from_history(
            history_path=str(hist_path),
            experiment_id="exp_from_hist",
            config_name="exp_001",
            model_name="ResidualThermalSR",
        )
        assert os.path.exists(path)

        content = Path(path).read_text(encoding="utf-8")
        # Best epoch = 3 (val_loss 0.3 minimum)
        assert "28.00" in content  # PSNR at best epoch
        assert "0.8500" in content  # SSIM at best epoch

    def test_empty_history(self, tmp_obsidian, tmp_path):
        """History kosong tidak boleh crash."""
        history = {
            "epoch": [], "train_loss": [], "val_loss": [],
            "lr": [], "psnr": [], "ssim": [], "mae": [],
        }
        hist_path = tmp_path / "empty_history.json"
        hist_path.write_text(json.dumps(history))

        path = log_experiment_from_history(
            history_path=str(hist_path),
            experiment_id="exp_empty",
            config_name="cfg",
            model_name="m",
        )
        assert os.path.exists(path)


# --------------------------------------------------------------------------- #
#  Test: list_experiments
# --------------------------------------------------------------------------- #

class TestListExperiments:
    def test_returns_list(self, tmp_obsidian):
        """list_experiments harus kembalikan list dict."""
        log_experiment(experiment_id="exp_x", exp_type="training",
                       config_name="c", model_name="m")
        log_experiment(experiment_id="exp_y", exp_type="evaluation",
                       config_name="c", model_name="m")

        experiments = list_experiments()
        assert len(experiments) == 2
        ids = [e["experiment_id"] for e in experiments]
        assert "exp_x" in ids
        assert "exp_y" in ids

    def test_empty_registry(self, tmp_obsidian):
        """Registry belum ada → list kosong."""
        assert list_experiments() == []
