"""Tes provenance sidecar (D.2)."""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.utils import provenance  # noqa: E402


def test_sha256_file_sama_dengan_hashlib(tmp_path):
    import hashlib
    p = tmp_path / "a.bin"
    data = b"x" * (2 * 1024 * 1024 + 7)
    p.write_bytes(data)
    assert provenance.sha256_file(str(p)) == hashlib.sha256(data).hexdigest()


def test_fingerprint_dataset_menghitung_npy_saja(tmp_path):
    d = tmp_path / "patches"
    (d / "val" / "hr").mkdir(parents=True)
    (d / "val" / "hr" / "a.npy").write_bytes(b"123")
    (d / "val" / "hr" / "b.npy").write_bytes(b"4567")
    (d / "val" / "catatan.txt").write_text("abaikan")
    fp = provenance.dataset_fingerprint(str(d))
    assert fp["ada"] is True
    assert fp["n_files"] == 2
    assert fp["total_bytes"] == 7
    assert len(fp["hash_daftar"]) == 64

    kosong = provenance.dataset_fingerprint(str(tmp_path / "tidak_ada"))
    assert kosong["ada"] is False


def test_sidecar_ditulis_di_sebelah_metrics_dan_bisa_diverifikasi(tmp_path):
    metrik = tmp_path / "final_results_val_full.json"
    metrik.write_text(json.dumps({"model": {"PSNR_mean": 57.04}}, indent=2))
    sha_asli = provenance.sha256_file(str(metrik))

    meta = provenance.build_meta(
        config_paths=[str(tmp_path / "tidak_ada.yaml")],
        dataset_dir=str(tmp_path), seed=42, argv=["x.py", "--split", "val"],
        extra={"split": "val"}, repo_root=str(tmp_path),
    )
    path = provenance.write_sidecar(str(metrik), meta)

    assert path == str(tmp_path / "final_results_val_full.meta.json")
    isi = json.loads(open(path, encoding="utf-8").read())
    assert isi["metrics_sha256"] == sha_asli
    assert isi["seed"] == 42
    assert isi["argv"][-2:] == ["--split", "val"]
    assert isi["config"][os.path.basename("tidak_ada.yaml")]["sha256"] is None
    assert len(isi["meta_sha256"]) == 64
    assert isi["runtime"]["python"]

    # JSON metrik tidak boleh berubah gara-gara sidecar
    assert provenance.sha256_file(str(metrik)) == sha_asli

    cek = provenance.verify_sidecar(str(metrik))
    assert cek["cocok"] is True

    # metrik diubah -> verifikasi harus gagal
    metrik.write_text(json.dumps({"model": {"PSNR_mean": 99.9}}))
    assert provenance.verify_sidecar(str(metrik))["cocok"] is False


def test_config_hash_mencatat_sha256_berkas_nyata(tmp_path):
    cfg = tmp_path / "exp_001.yaml"
    cfg.write_text("cloud_mask:\n  enabled: true\n")
    hasil = provenance.hash_configs([str(cfg)])
    assert hasil["exp_001.yaml"]["sha256"] == provenance.sha256_file(str(cfg))
    assert hasil["exp_001.yaml"]["path"].endswith("exp_001.yaml")


def test_git_info_mengembalikan_dict_tanpa_melempar(tmp_path):
    info = provenance.git_info(str(tmp_path))     # bukan repo -> None, bukan error
    assert set(info) == {"commit", "branch", "dirty", "dirty_files"}
    assert info["commit"] is None