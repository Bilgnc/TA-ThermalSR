"""Test generator gambar paper (arsitektur + perbandingan visual).

Ketentuan gambar ada di vault: `10_Paper/Ketentuan Gambar & Tabel Paper.md`.
Test ini memastikan gambar memang dihasilkan skrip (bukan manual) dan jejak
angkanya tersimpan, karena gambar tanpa angka yang dapat ditelusuri tidak sah
untuk laporan.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(PROJECT_ROOT, "backend")
CKPT_MAIN = os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "exp_004", "best_model.pth")
# make_comparison_figure.py masih memakai checkpoint dataset LAMA (pool 96).
# Penjaganya harus memeriksa berkas yang benar-benar dibutuhkan skrip itu, bukan
# exp_004 — kalau tidak, tes berhenti di-skip begitu exp_004 ada lalu gagal.
CKPT_LAMA = os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "best_model.pth")


def _run(script, *extra, timeout=500):
    return subprocess.run([sys.executable, "-u", os.path.join(BACKEND, "scripts", script),
                           *extra],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout)


@pytest.mark.skipif(not os.path.exists(CKPT_MAIN),
                    reason="checkpoint model utama tidak ada")
def test_diagram_arsitektur_dibuat_dari_checkpoint(tmp_path):
    res = _run("make_architecture_diagram.py", "--outdir", str(tmp_path))
    assert res.returncode == 0, res.stdout[-600:] + res.stderr[-400:]

    png = [p for p in os.listdir(tmp_path) if p.endswith(".png")]
    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert png and js, os.listdir(tmp_path)

    meta = json.loads(open(os.path.join(tmp_path, js[0]), encoding="utf-8").read())
    # angka harus berasal dari checkpoint nyata
    assert meta["n_params"] == 1_182_913
    assert meta["num_residual_blocks"] == 8
    assert meta["features"] == 64
    assert meta["upscale_factor"] == 4
    # model resmi exp_004 (bukan checkpoint dataset lama, epoch 38)
    assert meta["ckpt_epoch"] == 19
    assert meta["patch_size_hr"] == 256 and meta["patch_size_lr"] == 64
    assert meta["loss"] == "l1"
    assert os.path.getsize(os.path.join(tmp_path, png[0])) > 20_000


def test_diagram_arsitektur_tanpa_checkpoint_tetap_jalan(tmp_path):
    """Tanpa checkpoint: pakai default config, tidak boleh crash."""
    res = _run("make_architecture_diagram.py", "--outdir", str(tmp_path),
               "--ckpt", str(tmp_path / "tidak_ada.pth"))
    assert res.returncode == 0, res.stdout[-500:]
    assert any(p.endswith(".png") for p in os.listdir(tmp_path))


@pytest.mark.skipif(not os.path.exists(CKPT_LAMA),
                    reason="checkpoint dataset lama (dipakai make_comparison_figure) tidak ada")
def test_figure_perbandingan_menyimpan_jejak_angka(tmp_path):
    res = _run("make_comparison_figure.py", "--pool", "96", "--n-examples", "1",
               "--outdir", str(tmp_path), "--dpi", "100")
    assert res.returncode == 0, res.stdout[-800:] + res.stderr[-500:]

    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert js, os.listdir(tmp_path)
    trace = json.loads(open(os.path.join(tmp_path, js[0]), encoding="utf-8").read())

    assert trace["protocol"].startswith("identik")
    assert len(trace["examples"]) == 1
    met = trace["examples"][0]["metrics"]
    # semua metode harus punya angka pada patch yang sama
    for m in ("Bicubic", "Bilinear", "Ours (ResidualThermalSR)", "ESPCN", "EDSR"):
        assert m in met, m
        assert isinstance(met[m]["PSNR"], (int, float))
        assert 0.0 <= float(met[m]["SSIM"]) <= 1.0
    # patch ID dicatat untuk caption
    assert trace["examples"][0]["patch"]


PAIRED_JSON = os.path.join(PROJECT_ROOT, "results", "metrics",
                          "paired_comparison_val_full.json")


@pytest.mark.skipif(not os.path.exists(PAIRED_JSON),
                    reason="hasil uji berpasangan belum ada di mesin ini")
def test_figure_uji_berpasangan_4_panel(tmp_path):
    res = _run("make_paired_figure.py", "--outdir", str(tmp_path),
               "--json", PAIRED_JSON, "--dpi", "100")
    assert res.returncode == 0, res.stdout[-700:] + res.stderr[-400:]

    png = [p for p in os.listdir(tmp_path) if p.endswith(".png")]
    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert png and js, os.listdir(tmp_path)

    trace = json.loads(open(os.path.join(tmp_path, js[0]), encoding="utf-8").read())
    assert trace["n_patches"] == 26256
    pairs = {c["pair"]: c for c in trace["comparisons"]}
    # klaim inti Bab IV harus ikut terbawa ke gambar
    assert pairs["main vs edsr"]["mean_diff_db"] == pytest.approx(0.261, abs=0.01)
    assert pairs["main vs edsr"]["win_rate_a_over_b"] == pytest.approx(0.757, abs=0.01)
    assert pairs["main vs bicubic"]["mean_diff_db"] == pytest.approx(5.305, abs=0.01)


def test_diagram_alur_pipeline_10_tahap(tmp_path):
    """Alur pipeline harus sama dengan daftar 10 tahap di Bab III §3.9 (dataset EE)."""
    res = _run("make_pipeline_diagram.py", "--outdir", str(tmp_path), "--dpi", "100")
    assert res.returncode == 0, res.stdout[-600:] + res.stderr[-400:]
    png = [p for p in os.listdir(tmp_path) if p.endswith(".png")]
    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert png and js, os.listdir(tmp_path)
    meta = json.loads(open(os.path.join(tmp_path, js[0]), encoding="utf-8").read())
    assert meta["n_steps"] == 10
    # setiap tahap harus menunjuk sumber kode/artefak nyata (bukan ilustrasi kosong)
    assert all(s.get("source") for s in meta["steps"])
    srcs = " ".join(s["source"] for s in meta["steps"])
    assert "preprocess_ee_patches.py" in srcs and "residual_thermal_sr.py" in srcs
    assert any("DEC-021" in c for c in meta["conventions"])


@pytest.mark.skipif(
    not os.path.exists(os.path.join(PROJECT_ROOT, "dataset", "raw", "landsat_java",
                                    "LC91170642023270LGN00_ST_B10.tif")),
    reason="scene Landsat mentah tidak ada (dataset/raw di-gitignore)")
def test_panel_qc_dua_varian(tmp_path):
    res = _run("make_qc_figure.py", "--outdir", str(tmp_path), "--tile", "128",
               "--dpi", "100")
    assert res.returncode == 0, res.stdout[-700:] + res.stderr[-400:]
    pngs = sorted(p for p in os.listdir(tmp_path) if p.endswith(".png"))
    assert any("nyata" in p for p in pngs), pngs
    assert any("demo" in p for p in pngs), pngs

    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")][0]
    trace = json.loads(open(os.path.join(tmp_path, js), encoding="utf-8").read())
    # varian nyata harus jujur menyatakan QA tidak tersedia
    nyata = trace["figures"]["nyata"]
    assert nyata["qa_available"] is False
    assert any("QA_PIXEL tidak tersedia" in n for n in nyata["notes"])
    assert 0.0 <= nyata["summary"]["valid_fraction"] <= 1.0
    # varian demo harus berlabel sintetik + memunculkan flag awan
    demo = trace["figures"]["demo"]
    assert "SINTETIK" in demo["label"]
    assert demo["qa_available"] is True
    for f in ("cloud", "cirrus", "cloud_shadow", "dilated_cloud", "fill"):
        assert demo["summary"]["flags"].get(f, 0) > 0, f


def test_opsi_pengaman_figure_ada():
    """Opsi anti-cherry-picking & anti-OOM harus ada di skrip."""
    src = open(os.path.join(BACKEND, "scripts", "make_comparison_figure.py"),
               encoding="utf-8").read()
    assert "--min-bicubic-psnr" in src, "filter patch degeneratif hilang"
    assert "kasus terburuk" in src, "kasus terburuk wajib ada (anti cherry-pick)"
    assert "--spread" in src, "pemilihan contoh tersebar lintas-split hilang"
    # tahap render harus terpisah dari tahap pemindaian (pelajaran OOM 5.000 patch)
    assert "Tahap 2" in src, "render harus dipisah dari pemindaian metrik"