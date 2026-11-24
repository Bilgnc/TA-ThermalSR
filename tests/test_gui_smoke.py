"""Smoke test GUI Streamlit (AppTest) — pastikan app jalan & tab Peta ada.

Tujuan: menangkap GUI yang rusak (import error, tab hilang, exception saat
render) dalam suite pytest, bukan saat demo ke pembimbing.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py"))

_SCENE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset", "raw",
                                      "landsat_java", "LC91170642023270LGN00_ST_B10.tif"))
perlu_scene = pytest.mark.skipif(
    not os.path.exists(_SCENE),
    reason="scene Landsat mentah tidak ada (dataset/raw di-gitignore)")


@pytest.fixture(scope="module")
def app_test():
    at_cls = pytest.importorskip("streamlit.testing.v1").AppTest
    at = at_cls.from_file(APP, default_timeout=300)
    at.run()
    return at


def test_no_exception(app_test):
    """App harus render tanpa exception."""
    assert not app_test.exception, [e.value for e in app_test.exception]


def test_three_main_tabs(app_test):
    """Tab utama: Super-Resolution, Tentang Model, Peta Penuh Jawa."""
    labels = [t.label for t in app_test.tabs]
    joined = " | ".join(labels)
    assert "Super-Resolution" in joined
    assert "tentang model" in joined.lower()
    assert "peta penuh jawa" in joined.lower(), f"tab peta hilang: {labels}"


def test_peta_tab_has_render_button(app_test):
    """Tab peta menyediakan tombol Render Ulang Peta."""
    labels = [b.label for b in app_test.button]
    assert any("render ulang peta" in l.lower() for l in labels), labels


@perlu_scene
def test_qc_panel_cloud_mask_terlihat(app_test):
    """Panel Quality Control Citra (cloud mask) muncul di alur utama.

    Sumber default (Google Earth Engine → Landsat) melewati QC, sehingga panel
    harus ter-render beserta status QA_PIXEL yang jujur.
    """
    teks = " ".join(m.value for m in app_test.markdown)
    assert "quality control citra" in teks.lower(), "panel QC cloud mask tidak ter-render"
    assert "cloud mask" in teks.lower()


@perlu_scene
def test_qc_state_tersimpan_di_session(app_test):
    """Keputusan QC (valid fraction + ambang) disimpan untuk gerbang metrik."""
    qc = app_test.session_state.get("cloud_qc")
    assert qc is not None, "session_state['cloud_qc'] tidak diisi"
    assert 0.0 <= float(qc["valid_fraction"]) <= 1.0
    assert float(qc["min_valid_fraction"]) == pytest.approx(0.80)