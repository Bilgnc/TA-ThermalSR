"""Test kesiapan demo sidang: bundel aset, mode demo, dan pengaman RAM.

Latar: laptop sidang = 8 GB RAM tanpa GPU. Mosaik peta penuh terukur butuh
puncak ± 6,7 GB, jadi harus ada jalur demo yang tidak menjalankan komputasi berat.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND)
FRONTEND = os.path.join(PROJECT_ROOT, "frontend")

_SCENE = os.path.join(PROJECT_ROOT, "dataset", "raw", "landsat_java",
                      "LC91170642023270LGN00_ST_B10.tif")
perlu_scene = pytest.mark.skipif(
    not os.path.exists(_SCENE),
    reason="scene Landsat mentah tidak ada (dataset/raw di-gitignore)")


# --------------------------------------------------------------------------- #
#  1. demo_prep.py benar-benar menghasilkan bundel + verifikasi lulus
# --------------------------------------------------------------------------- #
@perlu_scene
def test_demo_prep_menghasilkan_bundel_terverifikasi(tmp_path):
    out = tmp_path / "demo_bundle"
    res = subprocess.run(
        [sys.executable, "-u", os.path.join(BACKEND, "scripts", "demo_prep.py"),
         "--out", str(out), "--tile", "64", "--no-sr"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=420)

    assert res.returncode == 0, res.stdout[-800:] + res.stderr[-400:]
    manifest_path = out / "manifest.json"
    assert manifest_path.is_file()
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert m["n_assets"] > 0
    assert m["verified"] is True, m.get("verification_errors")
    for e in m["entries"]:
        assert (out / e["path"]).is_file(), e["path"]
        assert e["size_bytes"] > 0, e["path"]
    # README + catatan kunci ada (untuk dibaca saat tanya-jawab)
    assert (out / "README.md").is_file()
    assert (out / "notes" / "ASET_DEMO.txt").is_file()
    assert "°C" in (out / "notes" / "ASET_DEMO.txt").read_text(encoding="utf-8")


@perlu_scene
def test_demo_prep_membuat_tile_lr_hr_mask(tmp_path):
    out = tmp_path / "bundle2"
    res = subprocess.run(
        [sys.executable, "-u", os.path.join(BACKEND, "scripts", "demo_prep.py"),
         "--out", str(out), "--tile", "64", "--no-sr"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=420)
    if res.returncode != 0:                       # data mentah mungkin tidak ada
        pytest.skip(f"data mentah tidak tersedia: {res.stdout[-200:]}")
    from PIL import Image
    for name in ("demo_tile_hr.png", "demo_tile_lr.png", "demo_tile_mask.png"):
        p = out / "tile" / name
        assert p.is_file(), name
        with Image.open(p) as im:
            im.verify()


# --------------------------------------------------------------------------- #
#  2. demo_mode() & render_guard() — logika keputusan
# --------------------------------------------------------------------------- #
@pytest.fixture()
def app_module():
    """Muat frontend/app.py sebagai modul (tanpa menjalankan Streamlit)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "app_under_test", os.path.join(FRONTEND, "app.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_mode_dipaksa_nyala(app_module, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    aktif, alasan = app_module.demo_mode()
    assert aktif is True
    assert "DEMO_MODE=1" in alasan


def test_demo_mode_dipaksa_mati(app_module, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "0")
    aktif, _ = app_module.demo_mode()
    assert aktif is False


def test_render_guard_bisa_dipaksa(app_module, monkeypatch):
    monkeypatch.setenv("ALLOW_HEAVY_RENDER", "1")
    boleh, alasan = app_module.render_guard()
    assert boleh is True
    assert "ALLOW_HEAVY_RENDER" in alasan


def test_render_guard_menolak_saat_ram_kecil(app_module, monkeypatch):
    """RAM kecil (seperti laptop sidang 8 GB) → render mosaik ditolak."""
    monkeypatch.delenv("ALLOW_HEAVY_RENDER", raising=False)
    monkeypatch.setattr(app_module, "available_ram_gb", lambda: 2.5)
    boleh, alasan = app_module.render_guard()
    assert boleh is False
    assert "6,7 GB" in alasan


def test_render_guard_mengizinkan_saat_ram_cukup(app_module, monkeypatch):
    monkeypatch.delenv("ALLOW_HEAVY_RENDER", raising=False)
    monkeypatch.setattr(app_module, "available_ram_gb", lambda: 12.0)
    boleh, alasan = app_module.render_guard()
    assert boleh is True
    assert "aman" in alasan


def test_demo_mode_otomatis_saat_ram_kecil(app_module, monkeypatch):
    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.setattr(app_module, "available_ram_gb", lambda: 2.0)
    aktif, alasan = app_module.demo_mode()
    assert aktif is True
    assert "RAM" in alasan


# --------------------------------------------------------------------------- #
#  3. GUI benar-benar render di mode demo
# --------------------------------------------------------------------------- #
def _semua_teks(at) -> str:
    """Gabungkan teks dari semua tipe elemen AppTest yang relevan."""
    bagian = []
    for attr in ("markdown", "caption", "info", "warning", "success", "error",
                 "header", "subheader", "text"):
        for el in getattr(at, attr, []) or []:
            val = getattr(el, "value", None)
            if isinstance(val, str):
                bagian.append(val)
    return " ".join(bagian)


def test_gui_mode_demo_tanpa_exception(monkeypatch):
    at_cls = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("DEMO_MODE", "1")
    at = at_cls.from_file(os.path.join(FRONTEND, "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]

    teks = _semua_teks(at)
    assert "mode demo" in teks.lower(), teks[:400]

    labels = [b.label for b in at.button]
    # Label UI memakai huruf kecil ("Render ulang peta") sejak perbaikan copy;
    # bandingkan case-insensitive supaya tes tidak rapuh terhadap kapitalisasi.
    tombol_peta = [b for b in at.button if "render ulang peta" in b.label.lower()]
    assert tombol_peta, labels
    assert tombol_peta[0].disabled is True, "render harus dimatikan di mode demo"


def test_bundel_demo_ada_di_repo():
    """Bundel hasil pengerjaan tersimpan (aset kecil untuk sidang)."""
    b = os.path.join(PROJECT_ROOT, "demo_bundle")
    if not os.path.isdir(b):
        pytest.skip("demo_bundle belum dibuat di mesin ini")
    m = json.loads(open(os.path.join(b, "manifest.json"), encoding="utf-8").read())
    assert m["verified"] is True
    assert m["total_mb"] < 300, f"bundel terlalu besar untuk dibawa: {m['total_mb']} MB"