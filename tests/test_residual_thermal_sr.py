"""Test untuk model Residual Thermal SR.

Fokus pengujian:
1. Bentuk keluaran sesuai masukan.
2. Residual head benar-benar mulai dari nol (output awal = bicubic).
3. Fungsi kerugian memberi nilai nol saat prediksi sama dengan target.
4. Model dapat dilatih satu langkah tanpa error (uji backpropagation).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

torch = pytest.importorskip("torch")

from src.models.residual_thermal_sr import (
    ResidualThermalSR,
    ThermalSRLoss,
    build_model,
    count_parameters,
)


def test_output_shape_matches_input():
    model = build_model(in_channels=4, num_blocks=2, features=16)
    x = torch.rand(2, 4, 32, 32)
    y = model(x)
    assert y.shape == (2, 1, 32, 32)


def test_output_range_is_bounded():
    model = build_model(in_channels=4, num_blocks=2, features=16)
    x = torch.rand(2, 4, 32, 32)
    y = model(x)
    assert float(y.min()) >= 0.0
    assert float(y.max()) <= 1.0


def test_zero_init_head_starts_at_bicubic():
    """Pada inisialisasi, keluaran harus sama dengan kanal 0 (bicubic)."""
    model = build_model(in_channels=4, num_blocks=2, features=16)
    x = torch.rand(2, 4, 32, 32)
    y = model(x)
    base = model.forward_base_only(x)
    assert torch.allclose(y, base, atol=1e-6), (
        "Output awal harus sama dengan basis bicubic karena residual head "
        "diinisialisasi nol."
    )


def test_rejects_wrong_dimensionality():
    model = build_model(in_channels=4, num_blocks=1, features=8)
    with pytest.raises(ValueError):
        model(torch.rand(4, 32, 32))  # 3 dimensi, bukan 4


def test_loss_zero_for_identical_input():
    loss_fn = ThermalSRLoss()
    x = torch.rand(2, 1, 16, 16)
    val = loss_fn(x, x)
    assert float(val) < 1e-6


def test_loss_positive_for_different_input():
    loss_fn = ThermalSRLoss()
    a = torch.zeros(2, 1, 16, 16)
    b = torch.ones(2, 1, 16, 16)
    assert float(loss_fn(a, b)) > 0.0


def test_gradient_flows_to_residual_head():
    """Residual head harus menerima gradien meski bobotnya mulai dari nol."""
    model = build_model(in_channels=4, num_blocks=2, features=16)
    x = torch.rand(2, 4, 16, 16)
    target = torch.rand(2, 1, 16, 16)
    loss = ThermalSRLoss()(model(x), target)
    loss.backward()

    head_grad = model.residual_head.weight.grad
    assert head_grad is not None, "Residual head tidak menerima gradien"
    assert float(head_grad.abs().sum()) > 0.0, "Gradien residual head nol"


def test_upstream_gradients_appear_after_head_moves():
    """Setelah head bergerak dari nol, gradien harus mengalir ke lapisan awal.

    Pada langkah pertama, gradien ke lapisan sebelum residual head memang nol
    karena bobot head masih nol. Ini perilaku yang disengaja (zero-init head).
    Setelah satu langkah optimisasi, bobot head tidak lagi nol sehingga
    gradien mulai mengalir ke seluruh jaringan.
    """
    torch.manual_seed(0)
    model = build_model(in_channels=4, num_blocks=2, features=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = ThermalSRLoss()

    x = torch.rand(2, 4, 16, 16)
    target = torch.rand(2, 1, 16, 16)

    # Langkah pertama: hanya residual head yang menerima gradien.
    opt.zero_grad()
    loss_fn(model(x), target).backward()
    assert float(model.head.weight.grad.abs().sum()) == 0.0
    opt.step()

    # Langkah kedua: gradien harus mengalir ke lapisan awal.
    opt.zero_grad()
    loss_fn(model(x), target).backward()
    assert float(model.head.weight.grad.abs().sum()) > 0.0, (
        "Setelah head bergerak, gradien harus mengalir ke lapisan awal"
    )


def test_upstream_parameters_update_after_training():
    """Semua parameter harus berubah setelah beberapa langkah latih."""
    torch.manual_seed(0)
    model = build_model(in_channels=4, num_blocks=2, features=16)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = ThermalSRLoss()
    x = torch.rand(4, 4, 16, 16)
    target = torch.rand(4, 1, 16, 16)

    for _ in range(5):
        opt.zero_grad()
        loss_fn(model(x), target).backward()
        opt.step()

    unchanged = [n for n, p in model.named_parameters()
                 if torch.equal(p.detach(), before[n])]
    assert not unchanged, f"Parameter tidak berubah: {unchanged}"


def test_one_training_step_reduces_loss():
    """Satu langkah optimisasi harus menurunkan kerugian."""
    torch.manual_seed(0)
    model = build_model(in_channels=4, num_blocks=2, features=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = ThermalSRLoss()

    x = torch.rand(4, 4, 16, 16)
    target = torch.rand(4, 1, 16, 16)

    before = float(loss_fn(model(x), target))
    for _ in range(5):
        opt.zero_grad()
        loss = loss_fn(model(x), target)
        loss.backward()
        opt.step()
    after = float(loss_fn(model(x), target))

    assert after < before, f"Kerugian tidak turun: {before:.5f} -> {after:.5f}"


def test_parameter_count_reasonable():
    model = build_model(in_channels=4, num_blocks=8, features=64)
    n = count_parameters(model)
    assert n > 100_000, f"Model terlalu kecil: {n} parameter"
    assert n < 5_000_000, f"Model terlalu besar: {n} parameter"


def test_gpu_forward_if_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA tidak tersedia")
    model = build_model(in_channels=4, num_blocks=2, features=16).cuda()
    x = torch.rand(2, 4, 32, 32, device="cuda")
    y = model(x)
    assert y.device.type == "cuda"
    assert y.shape == (2, 1, 32, 32)


def test_sobel_magnitude_shape():
    x = torch.rand(2, 1, 16, 16)
    mag = ThermalSRLoss._sobel_magnitude(x)
    assert mag.shape == x.shape
    assert float(mag.min()) >= 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
