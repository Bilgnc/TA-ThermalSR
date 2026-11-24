"""Tests for inference script."""
import os
import sys
import tempfile

import numpy as np
import pytest
import torch

# Add backend src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend", "scripts"))

from models.residual_thermal_sr import ResidualThermalSR


# Import inference functions
from inference import (
    normalize_temp,
    denormalize_temp,
    split_into_patches,
    merge_patches,
)


class TestNormalization:
    """Test temperature normalization."""

    def test_normalize_range(self):
        """Normalized values should be in [0, 1]."""
        temps = np.array([0.0, 20.0, 50.0, 90.0], dtype=np.float32)
        norm = normalize_temp(temps)
        assert norm.min() >= 0.0
        assert norm.max() <= 1.0

    def test_normalize_zero_temp(self):
        """0°C should normalize to 0.111 (10/100)."""
        temp = np.array([0.0], dtype=np.float32)
        norm = normalize_temp(temp)
        np.testing.assert_allclose(norm, [10 / 100], atol=1e-6)

    def test_denormalize_inverse(self):
        """Denormalize should be inverse of normalize."""
        temps = np.array([15.0, 25.0, 35.0, 45.0], dtype=np.float32)
        norm = normalize_temp(temps)
        recovered = denormalize_temp(norm)
        np.testing.assert_allclose(recovered, temps, atol=1e-5)

    def test_normalize_clipping(self):
        """Values outside range should be clipped."""
        temps = np.array([-50.0, 200.0], dtype=np.float32)
        norm = normalize_temp(temps)
        assert norm[0] == 0.0
        assert norm[1] == 1.0


class TestPatchOperations:
    """Test patch splitting and merging."""

    def test_split_dimensions(self):
        """Split should produce correct grid."""
        image = np.random.rand(96, 96).astype(np.float32)
        patches, n_rows, n_cols = split_into_patches(image, 24, 24)
        assert len(patches) == 16  # 4x4 grid
        assert n_rows == 4
        assert n_cols == 4

    def test_split_patch_shape(self):
        """Each patch should be patch_size x patch_size."""
        image = np.random.rand(100, 100).astype(np.float32)
        patches, _, _ = split_into_patches(image, 24, 24)
        for _, _, patch in patches:
            assert patch.shape == (24, 24)

    def test_merge_identity(self):
        """Merging non-overlapping patches should reconstruct original."""
        image = np.random.rand(96, 96).astype(np.float32)
        patches, n_rows, n_cols = split_into_patches(image, 24, 24)
        # Upscale patches by 4x for merge
        sr_patches = [(r * 4, c * 4, np.repeat(np.repeat(p, 4, axis=0), 4, axis=1))
                      for r, c, p in patches]
        merged = merge_patches(sr_patches, n_rows, n_cols, 96)
        # Should reconstruct original at 4x resolution
        expected = np.repeat(np.repeat(image, 4, axis=0), 4, axis=1)
        np.testing.assert_allclose(merged, expected, atol=1e-6)

    def test_split_non_divisible(self):
        """Image not divisible by patch_size should still work."""
        image = np.random.rand(50, 50).astype(np.float32)
        patches, n_rows, n_cols = split_into_patches(image, 24, 24)
        assert n_rows == 3  # ceil(50/24) = 3
        assert n_cols == 3
        assert len(patches) > 0

    def test_merge_shape(self):
        """Merged output should have correct dimensions."""
        image = np.random.rand(48, 48).astype(np.float32)
        patches, n_rows, n_cols = split_into_patches(image, 24, 24)
        sr_patches = [(r * 4, c * 4, np.zeros((96, 96), dtype=np.float32))
                      for r, c, p in patches]
        merged = merge_patches(sr_patches, n_rows, n_cols, 96)
        assert merged.shape == (192, 192)


class TestModelInference:
    """Test model inference with synthetic data."""

    @pytest.fixture
    def model(self):
        """Create a small model for testing."""
        model = ResidualThermalSR(
            in_channels=1,
            num_blocks=2,
            features=32,
            upscale_factor=4,
        )
        model.eval()
        return model

    def test_model_output_shape(self, model):
        """Model should upscale input by factor of 4."""
        x = torch.randn(1, 1, 24, 24)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (1, 1, 96, 96)

    def test_model_batch_inference(self, model):
        """Model should handle batch input."""
        x = torch.randn(4, 1, 24, 24)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (4, 1, 96, 96)

    def test_model_deterministic(self, model):
        """Same input should produce same output in eval mode."""
        x = torch.randn(1, 1, 24, 24)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        torch.testing.assert_close(out1, out2)

    def test_model_base_only(self, model):
        """forward_base_only should produce bicubic upscaled output."""
        x = torch.randn(1, 1, 24, 24)
        with torch.no_grad():
            base = model.forward_base_only(x)
        assert base.shape == (1, 1, 96, 96)

    def test_model_handles_nodata(self, model):
        """Model should handle all-zero (NoData) patches without NaN."""
        x = torch.zeros(1, 1, 24, 24)
        with torch.no_grad():
            output = model(x)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestEndToEnd:
    """End-to-end inference pipeline test."""

    def test_full_pipeline_synthetic(self):
        """Full pipeline: normalize -> split -> model -> merge -> denormalize."""
        # Create synthetic thermal image
        temp = np.full((48, 48), 25.0, dtype=np.float32)
        temp[10:20, 10:20] = 35.0  # Hot spot
        temp[30:40, 30:40] = 15.0  # Cool spot

        # Normalize
        norm = normalize_temp(temp)
        assert norm.shape == temp.shape

        # Split
        patches, n_rows, n_cols = split_into_patches(norm, 24, 24)
        assert len(patches) == 4  # 2x2 grid

        # Model inference
        model = ResidualThermalSR(
            in_channels=1, num_blocks=2, features=32, upscale_factor=4
        )
        model.eval()

        sr_patches = []
        with torch.no_grad():
            for row, col, patch in patches:
                x = torch.from_numpy(patch[None, None, :, :])
                out = model(x).squeeze().numpy()
                sr_patches.append((row * 4, col * 4, out))

        # Merge
        sr_image = merge_patches(sr_patches, n_rows, n_cols, 96)
        assert sr_image.shape == (192, 192)

        # Denormalize
        sr_temp = denormalize_temp(sr_image)
        assert sr_temp.shape == (192, 192)

        # Check output is reasonable
        assert not np.isnan(sr_temp).any()
        assert sr_temp.min() >= TEMP_MIN
        assert sr_temp.max() <= TEMP_MAX + 1  # Allow small overshoot


# Constants for tests
TEMP_MIN = -10.0
TEMP_MAX = 90.0
