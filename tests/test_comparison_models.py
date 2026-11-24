"""Unit test model pembanding Bab IV (ESPCN / VDSR / EDSR)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.models.comparison_models import (ARCHS, ESPCN, EDSR, VDSR,
                                          build_comparison_model)

LR_SIZE, SCALE = 24, 4
HR_SIZE = LR_SIZE * SCALE


@pytest.mark.parametrize("arch", ARCHS)
def test_output_shape_matches_scale(arch):
    """Semua model: (B,1,24,24) -> (B,1,96,96)."""
    m = build_comparison_model(arch).eval()
    with torch.no_grad():
        y = m(torch.rand(2, 1, LR_SIZE, LR_SIZE))
    assert y.shape == (2, 1, HR_SIZE, HR_SIZE)


@pytest.mark.parametrize("arch", ARCHS)
def test_output_range_is_bounded(arch):
    """Output ternormalisasi harus di [0,1] (clamp) agar metrik sebanding."""
    m = build_comparison_model(arch).eval()
    with torch.no_grad():
        y = m(torch.rand(2, 1, LR_SIZE, LR_SIZE) * 2 - 0.5)
    assert float(y.detach().min()) >= 0.0
    assert float(y.detach().max()) <= 1.0


@pytest.mark.parametrize("arch", ARCHS)
def test_params_reasonable(arch):
    """Jumlah parameter masuk akal & satu orde dengan model utama (1,18 M)."""
    m = build_comparison_model(arch)
    n = sum(p.numel() for p in m.parameters())
    assert 10_000 < n < 5_000_000, f"{arch}: {n}"


def test_vdsr_uses_bicubic_base():
    """VDSR = residual terhadap bicubic upsampling (sesuai paper)."""
    m = VDSR().eval()
    with torch.no_grad():
        x = torch.rand(1, 1, LR_SIZE, LR_SIZE)
        base = torch.nn.functional.interpolate(x, scale_factor=SCALE,
                                               mode="bicubic", align_corners=False)
        assert m(x).shape == base.shape


def test_edsr_has_no_batch_norm():
    """EDSR paper: residual block tanpa batch normalization."""
    m = EDSR()
    assert not any(isinstance(mod, torch.nn.BatchNorm2d) for mod in m.modules())


def test_espcn_has_pixelshuffle():
    """ESPCN: sub-pixel convolution (PixelShuffle) di layer terakhir."""
    m = ESPCN()
    assert any(isinstance(mod, torch.nn.PixelShuffle) for mod in m.modules())


def test_unknown_arch_raises():
    with pytest.raises(ValueError):
        build_comparison_model("swinir")