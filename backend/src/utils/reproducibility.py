"""Modul reproducibility: seed, deterministic mode, config manifest, checksum.

Memastikan setiap eksperimen training dapat direproduksi:
    1. Seed setting (Python, NumPy, PyTorch)
    2. Deterministic mode (cuDNN, cublas)
    3. Config manifest (snapshot konfigurasi + versi library)
    4. Checksum dataset (verifikasi integritas data)

Pemakaian:
    from src.utils.reproducibility import (
        set_global_seed,
        create_config_manifest,
        compute_file_checksum,
        verify_dataset_checksums,
    )
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
#  1. Seed & deterministic mode
# --------------------------------------------------------------------------- #

def set_global_seed(seed: int = 42, deterministic: bool = True) -> Dict[str, Any]:
    """Atur seed global untuk Python, NumPy, PyTorch, dan aktifkan mode deterministik.

    Args:
        seed: Nilai seed.
        deterministic: Bila True, pakai mode deterministik PyTorch
            (sedikit lebih lambat tapi hasil dapat direproduksi).

    Returns:
        Dict berisi info seed dan status deterministik.
    """
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            # cudnn deterministik
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass

    return {
        "seed": seed,
        "deterministic": deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "cudnn_deterministic": deterministic,
        "cudnn_benchmark": not deterministic,
    }


# --------------------------------------------------------------------------- #
#  2. Config manifest
# --------------------------------------------------------------------------- #

def create_config_manifest(
    config_path: str,
    output_dir: str = "results/manifests",
    extra_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Buat snapshot konfigurasi + versi library + info sistem.

    Manifest disimpan sebagai JSON di output_dir/manifest_<timestamp>.json.

    Args:
        config_path: Path ke file YAML konfigurasi training.
        output_dir: Direktori output untuk manifest.
        extra_info: Info tambahan (mis. dataset path, model name).

    Returns:
        Path file manifest.
    """
    import yaml

    os.makedirs(output_dir, exist_ok=True)

    # Baca config
    config_content = {}
    with open(config_path, "r") as f:
        config_content = yaml.safe_load(f) or {}

    # Kumpulkan versi library
    lib_versions = _collect_library_versions()

    # Info sistem
    sys_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
    }

    # GPU info
    gpu_info = _collect_gpu_info()

    # Timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Checksum config file
    config_checksum = compute_file_checksum(config_path)

    manifest = {
        "manifest_created": datetime.now().isoformat(),
        "timestamp": timestamp,
        "config_path": str(config_path),
        "config_checksum": config_checksum,
        "config_content": config_content,
        "library_versions": lib_versions,
        "system_info": sys_info,
        "gpu_info": gpu_info,
        "extra_info": extra_info or {},
    }

    # Simpan
    config_name = Path(config_path).stem
    filename = f"manifest_{config_name}_{timestamp}.json"
    out_path = os.path.join(output_dir, filename)

    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[reproducibility] Manifest tersimpan: {out_path}")
    return out_path


def _collect_library_versions() -> Dict[str, str]:
    """Kumpulkan versi library penting."""
    versions: Dict[str, str] = {}

    libs = [
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("skimage", "scikit-image"),
        ("xarray", "xarray"),
        ("rioxarray", "rioxarray"),
        ("streamlit", "streamlit"),
        ("yaml", "pyyaml"),
        ("matplotlib", "matplotlib"),
        ("pymupdf", "pymupdf"),
    ]

    for import_name, pip_name in libs:
        try:
            mod = __import__(import_name)
            ver = getattr(mod, "__version__", "unknown")
            versions[pip_name] = ver
        except ImportError:
            versions[pip_name] = "not installed"

    # Python
    versions["python"] = sys.version

    return versions


def _collect_gpu_info() -> Dict[str, Any]:
    """Kumpulkan info GPU bila PyTorch + CUDA tersedia."""
    info: Dict[str, Any] = {"cuda_available": False}

    try:
        import torch
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["total_memory_gb"] = round(props.total_memory / 1e9, 2)
            info["major"] = props.major
            info["minor"] = props.minor
            info["pytorch_version"] = torch.__version__
    except ImportError:
        pass

    return info


# --------------------------------------------------------------------------- #
#  3. Checksum
# --------------------------------------------------------------------------- #

def compute_file_checksum(filepath: str, algorithm: str = "sha256") -> str:
    """Hitung checksum file.

    Args:
        filepath: Path ke file.
        algorithm: Algoritma hash (sha256, md5, sha1).

    Returns:
        Hex digest checksum.
    """
    h = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(65536)  # 64KB chunk
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_checksums(
    data_dir: str,
    extensions: Tuple[str, ...] = (".tif", ".tiff", ".nc", ".npy", ".npz"),
) -> List[Dict[str, Any]]:
    """Hitung checksum semua file data di direktori.

    Args:
        data_dir: Direktori data (mis. dataset/raw/).
        extensions: Ekstensi file yang dihitung.

    Returns:
        List dict: [{path, filename, size_bytes, checksum}, ...]
    """
    results: List[Dict[str, str]] = []
    data_path = Path(data_dir)

    if not data_path.exists():
        return results

    for filepath in sorted(data_path.rglob("*")):
        if filepath.suffix.lower() in extensions:
            try:
                checksum = compute_file_checksum(str(filepath))
                size = filepath.stat().st_size
                results.append({
                    "path": str(filepath.relative_to(data_path)),
                    "filename": filepath.name,
                    "size_bytes": int(size),
                    "checksum": checksum,
                })
            except (IOError, OSError) as exc:
                results.append({
                    "path": str(filepath.relative_to(data_path)),
                    "filename": filepath.name,
                    "error": str(exc),
                })

    return results


def verify_dataset_checksums(
    data_dir: str,
    manifest_path: str,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Verifikasi integritas dataset terhadap manifest.

    Args:
        data_dir: Direktori data.
        manifest_path: Path ke file manifest JSON (hasil create_config_manifest
            atau dataset manifest manual).

    Returns:
        Tuple (ok, detail) — ok=True bila semua checksum cocok.
    """
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    expected = manifest.get("dataset_checksums", [])
    if not expected:
        return True, [{"status": "no_checksums_in_manifest"}]

    expected_map = {item["path"]: item["checksum"] for item in expected}
    actual = compute_dataset_checksums(data_dir)
    actual_map = {item["path"]: item.get("checksum") for item in actual}

    details: List[Dict[str, Any]] = []
    all_ok = True

    for rel_path, exp_checksum in expected_map.items():
        act_checksum = actual_map.get(rel_path)
        if act_checksum is None:
            details.append({
                "path": rel_path,
                "status": "MISSING",
                "expected": exp_checksum,
            })
            all_ok = False
        elif act_checksum != exp_checksum:
            details.append({
                "path": rel_path,
                "status": "MISMATCH",
                "expected": exp_checksum,
                "actual": act_checksum,
            })
            all_ok = False
        else:
            details.append({
                "path": rel_path,
                "status": "OK",
                "checksum": act_checksum,
            })

    return all_ok, details


def create_dataset_manifest(
    data_dir: str,
    output_dir: str = "results/manifests",
    label: str = "dataset",
) -> str:
    """Buat manifest checksum dataset.

    Args:
        data_dir: Direktori data (mis. dataset/raw/).
        output_dir: Direktori output manifest.
        label: Label untuk manifest (mis. 'raw', 'processed').

    Returns:
        Path file manifest.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checksums = compute_dataset_checksums(data_dir)

    manifest = {
        "manifest_created": datetime.now().isoformat(),
        "timestamp": timestamp,
        "data_dir": str(data_dir),
        "label": label,
        "file_count": len(checksums),
        "dataset_checksums": checksums,
    }

    filename = f"dataset_manifest_{label}_{timestamp}.json"
    out_path = os.path.join(output_dir, filename)

    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[reproducibility] Dataset manifest tersimpan: {out_path} "
          f"({len(checksums)} file)")
    return out_path
