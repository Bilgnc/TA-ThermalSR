"""Smoke test untuk pipeline super-resolution citra termal."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

torch = pytest.importorskip("torch")


def test_normalize_image():
    """Normalisasi citra ke rentang [0, 1]."""
    from src.data.preprocessing import normalize_image
    img = np.random.randint(0, 256, (10, 10, 3), dtype=np.uint8)
    normalized = normalize_image(img)
    assert normalized.max() <= 1.0
    assert normalized.min() >= 0.0


def test_model_forward():
    """Satu forward pass pada model Residual Thermal SR."""
    from src.models.residual_thermal_sr import get_model
    model = get_model(in_channels=4)
    x = torch.rand(1, 4, 64, 64)
    out = model(x)
    assert out.shape == (1, 1, 64, 64)


def test_metric_calculation():
    """Perhitungan metrik memakai argumen 'methods' (jamak)."""
    from src.evaluation.evaluator import calculate_metrics
    pred = np.random.rand(10, 10, 3).astype(np.float32)
    target = np.random.rand(10, 10, 3).astype(np.float32)
    metrics = calculate_metrics(pred, target, methods=("mae",))
    assert 'MAE' in metrics
    assert isinstance(metrics['MAE'], (int, float))


def test_metric_rejects_shape_mismatch():
    """Metrik harus menolak bentuk yang tidak sama."""
    from src.evaluation.evaluator import calculate_metrics
    with pytest.raises(ValueError):
        calculate_metrics(np.zeros((8, 8)), np.zeros((4, 4)))


def test_metric_r2_and_rmse():
    """Metrik tambahan RMSE dan R2 dapat dihitung."""
    from src.evaluation.evaluator import calculate_metrics
    a = np.random.rand(16, 16).astype(np.float32)
    b = np.random.rand(16, 16).astype(np.float32)
    m = calculate_metrics(a, b, methods=("rmse", "r2"))
    assert "RMSE" in m
    assert "R2" in m


def test_config_loading():
    """Berkas konfigurasi dapat dibaca."""
    import yaml
    cfg = os.path.join(os.path.dirname(__file__), "..", "configs", "exp_001.yaml")
    with open(cfg, "r") as f:
        config = yaml.safe_load(f)
    assert 'seed' in config
    assert 'model' in config


def test_baselines_run():
    """Baseline nearest dan bicubic menghasilkan ukuran target."""
    from src.models.baseline import bicubic_baseline, nearest_neighbor_baseline
    lr = np.random.rand(16, 16, 3).astype(np.float32)
    nn = nearest_neighbor_baseline(lr, (64, 64))
    bc = bicubic_baseline(lr, (64, 64))
    assert nn.shape == (64, 64, 3)
    assert bc.shape == (64, 64, 3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
