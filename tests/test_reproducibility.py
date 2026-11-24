"""Test untuk modul reproducibility: seed, manifest, checksum."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.utils.reproducibility import (
    compute_file_checksum,
    compute_dataset_checksums,
    create_config_manifest,
    create_dataset_manifest,
    set_global_seed,
    verify_dataset_checksums,
)


# --------------------------------------------------------------------------- #
#  Test: set_global_seed
# --------------------------------------------------------------------------- #

class TestSetGlobalSeed:
    def test_seed_reproducible(self):
        """Seed sama → tensor random sama."""
        info1 = set_global_seed(42, deterministic=False)
        import torch
        a = torch.rand(3, 3)

        info2 = set_global_seed(42, deterministic=False)
        b = torch.rand(3, 3)

        assert torch.allclose(a, b)
        assert info1["seed"] == 42
        assert info2["seed"] == 42

    def test_seed_different(self):
        """Seed beda → tensor random beda."""
        set_global_seed(42, deterministic=False)
        import torch
        a = torch.rand(3, 3)

        set_global_seed(99, deterministic=False)
        b = torch.rand(3, 3)

        assert not torch.allclose(a, b)

    def test_deterministic_flag(self):
        """Flag deterministic harus tercatat."""
        info = set_global_seed(42, deterministic=True)
        assert info["deterministic"] is True
        assert info["cudnn_deterministic"] is True

        info = set_global_seed(42, deterministic=False)
        assert info["deterministic"] is False
        assert info["cudnn_benchmark"] is True


# --------------------------------------------------------------------------- #
#  Test: compute_file_checksum
# --------------------------------------------------------------------------- #

class TestComputeFileChecksum:
    def test_checksum_consistent(self, tmp_path):
        """Checksum file yang sama harus konsisten."""
        f = tmp_path / "test.txt"
        f.write_text("hello world")
        c1 = compute_file_checksum(str(f))
        c2 = compute_file_checksum(str(f))
        assert c1 == c2
        assert len(c1) == 64  # sha256 hex = 64 chars

    def test_checksum_different_content(self, tmp_path):
        """File berbeda → checksum beda."""
        f1 = tmp_path / "a.txt"
        f1.write_text("hello")
        f2 = tmp_path / "b.txt"
        f2.write_text("world")
        assert compute_file_checksum(str(f1)) != compute_file_checksum(str(f2))

    def test_checksum_large_file(self, tmp_path):
        """File besar harus dapat dihitung tanpa OOM."""
        f = tmp_path / "large.bin"
        f.write_bytes(b"x" * (1024 * 1024))  # 1 MB
        c = compute_file_checksum(str(f))
        assert len(c) == 64


# --------------------------------------------------------------------------- #
#  Test: compute_dataset_checksums
# --------------------------------------------------------------------------- #

class TestComputeDatasetChecksums:
    def test_finds_files(self, tmp_path):
        """Harus menemukan semua file dengan ekstensi yang sesuai."""
        (tmp_path / "landsat").mkdir()
        (tmp_path / "landsat" / "a.tif").write_text("a")
        (tmp_path / "landsat" / "b.tif").write_text("b")
        (tmp_path / "era5").mkdir()
        (tmp_path / "era5" / "c.nc").write_text("c")
        (tmp_path / "readme.md").write_text("ignore me")

        results = compute_dataset_checksums(str(tmp_path))
        assert len(results) == 3
        filenames = [r["filename"] for r in results]
        assert "a.tif" in filenames
        assert "b.tif" in filenames
        assert "c.nc" in filenames
        assert "readme.md" not in filenames

    def test_empty_dir(self, tmp_path):
        """Direktori kosong → list kosong."""
        results = compute_dataset_checksums(str(tmp_path))
        assert results == []

    def test_nonexistent_dir(self, tmp_path):
        """Direktori tidak ada → list kosong, bukan crash."""
        results = compute_dataset_checksums(str(tmp_path / "nonexistent"))
        assert results == []


# --------------------------------------------------------------------------- #
#  Test: create_config_manifest
# --------------------------------------------------------------------------- #

class TestCreateConfigManifest:
    def test_manifest_created(self, tmp_path):
        """Manifest harus dibuat dan berisi field wajib."""
        import yaml
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.dump({"seed": 42, "epochs": 50}))
        out_dir = str(tmp_path / "manifests")

        path = create_config_manifest(str(cfg), output_dir=out_dir)
        assert os.path.exists(path)

        with open(path) as f:
            manifest = json.load(f)

        assert "config_content" in manifest
        assert manifest["config_content"]["seed"] == 42
        assert "library_versions" in manifest
        assert "system_info" in manifest
        assert "gpu_info" in manifest
        assert "config_checksum" in manifest

    def test_manifest_has_python_version(self, tmp_path):
        """Manifest harus mencatat versi Python."""
        import yaml
        cfg = tmp_path / "c.yaml"
        cfg.write_text("seed: 1")
        path = create_config_manifest(str(cfg), output_dir=str(tmp_path))

        with open(path) as f:
            manifest = json.load(f)

        # Versi Python harus ada dan bukan string kosong
        py_ver = manifest["system_info"]["python_version"]
        assert py_ver and len(py_ver) > 0
        assert "python" in manifest["library_versions"]


# --------------------------------------------------------------------------- #
#  Test: create_dataset_manifest + verify
# --------------------------------------------------------------------------- #

class TestDatasetManifest:
    def test_create_and_verify_ok(self, tmp_path):
        """Buat manifest, lalu verifikasi → harus OK."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.tif").write_text("thermal data")
        (data_dir / "b.nc").write_text("era5 data")

        out_dir = str(tmp_path / "manifests")
        manifest_path = create_dataset_manifest(str(data_dir), output_dir=out_dir)

        # Verifikasi
        ok, details = verify_dataset_checksums(str(data_dir), manifest_path)
        assert ok is True
        assert all(d["status"] == "OK" for d in details)

    def test_detect_missing_file(self, tmp_path):
        """File hilang → status MISSING."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.tif").write_text("data a")
        (data_dir / "b.nc").write_text("data b")

        manifest_path = create_dataset_manifest(str(data_dir),
                                                 output_dir=str(tmp_path))

        # Hapus b.nc
        (data_dir / "b.nc").unlink()

        ok, details = verify_dataset_checksums(str(data_dir), manifest_path)
        assert ok is False
        statuses = {d["path"]: d["status"] for d in details}
        assert statuses.get("b.nc") == "MISSING"

    def test_detect_modified_file(self, tmp_path):
        """File berubah → status MISMATCH."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        f = data_dir / "a.tif"
        f.write_text("original data")

        manifest_path = create_dataset_manifest(str(data_dir),
                                                 output_dir=str(tmp_path))

        # Ubah isi file
        f.write_text("modified data")

        ok, details = verify_dataset_checksums(str(data_dir), manifest_path)
        assert ok is False
        statuses = {d["path"]: d["status"] for d in details}
        assert statuses.get("a.tif") == "MISMATCH"
