"""Uji state sumber unggahan GUI (regresi 2026-10-28).

Bug nyata: `landsat_path`/`era5_path`/`npy_path` hanya di-set saat berkas
`usable` dan TIDAK PERNAH dihapus. Akibatnya, setelah pengguna mengunggah
berkas baru yang ditolak validasi, berkas valid LAMA tetap dipakai dan hasilnya
tampak berasal dari unggahan baru.
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend")))

pytest.importorskip("streamlit")


def _app():
    import importlib
    return importlib.import_module("app")


def test_unggahan_valid_menjadi_sumber_aktif():
    app = _app()
    d = app.keputusan_sumber(True, "/tmp/a.tif", "a.tif")
    assert d == {"path": "/tmp/a.tif", "nama": "a.tif", "sebab": "baru_valid"}


def test_unggahan_ditolak_menghapus_sumber_lama():
    """Ini inti bug: yang ditolak tidak boleh mewarisi path lama."""
    app = _app()
    d = app.keputusan_sumber(False, "/tmp/baru.tif", "baru.tif")
    assert d["path"] is None and d["nama"] is None
    assert d["sebab"] == "baru_ditolak"


def test_save_upload_memakai_hash_dan_tidak_menggandakan():
    app = _app()

    class FakeUpload:
        def __init__(self, nama: str, data: bytes):
            self.name = nama
            self._data = data

        def getbuffer(self):
            return memoryview(self._data)

    data = b"isi berkas uji 123"
    p1 = app.save_upload(FakeUpload("citra uji.tif", data))
    p2 = app.save_upload(FakeUpload("citra uji.tif", data))
    assert p1 == p2, "isi sama harus menghasilkan path yang sama (anti cache basi)"
    assert hashlib.sha1(data).hexdigest()[:12] in os.path.basename(p1)
    assert os.path.exists(p1) and os.path.getsize(p1) == len(data)
    assert " " not in os.path.basename(p1), "nama harus disanitasi"

    p3 = app.save_upload(FakeUpload("citra uji.tif", data + b"beda"))
    assert p3 != p1, "isi berbeda harus menghasilkan path berbeda"
    assert os.path.dirname(p1) == os.path.dirname(p3), "satu folder tetap, bukan temp baru"


def test_save_upload_tidak_memakai_nametemporaryfile():
    """Pastikan tidak kembali ke pola lama yang menumpuk berkas temp."""
    path = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py")
    src = open(path, encoding="utf-8").read()
    # cek PEMANGGILAN nyata, bukan penyebutan di docstring penjelas
    assert "tempfile.NamedTemporaryFile(" not in src
    assert "anthel_uploads" in src

def test_kunci_berkas_berubah_bila_isi_berkas_berubah(tmp_path):
    """Regresi 2026-10-28: cache yang di-key string path menyajikan hasil basi."""
    app = _app()
    f = tmp_path / "scene.tif"
    f.write_bytes(b"isi lama")
    k1 = app._kunci_berkas(str(f))
    assert str(f.resolve()) in k1

    import time
    time.sleep(0.01)
    f.write_bytes(b"isi baru yang lebih panjang")
    k2 = app._kunci_berkas(str(f))
    assert k2 != k1, "kunci cache harus berubah saat isi berkas berubah"

    assert app._kunci_berkas(None) == "none"
    assert app._kunci_berkas(str(tmp_path / "tidak_ada.tif")).endswith("|0|0")


def test_compute_cloud_qc_dipanggil_dengan_kunci_berkas():
    path = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py")
    src = open(path, encoding="utf-8").read()
    assert "compute_cloud_qc(" in src and "cache_key=_kunci_berkas(path)" in src
    assert "config_json=load_cloud_mask_config(CLOUD_CONFIG_PATH).signature()" in src
    # loader besar tidak boleh lagi di-dekorasi dengan nama publik tanpa kunci
    assert "@st.cache_resource\ndef load_landsat_hr" not in src


def test_kunci_berkas_menangkap_isi_beda_dengan_mtime_dan_ukuran_sama(tmp_path):
    """`cp -p` bisa mempertahankan mtime+ukuran; cuplikan hash harus menangkapnya."""
    app = _app()
    f = tmp_path / "same.tif"
    f.write_bytes(b"A" * 5000)
    st = os.stat(f)
    k1 = app._kunci_berkas(str(f))
    f.write_bytes(b"B" * 5000)              # ukuran sama
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))   # mtime sama
    k2 = app._kunci_berkas(str(f))
    assert k2 != k1, "isi berbeda dengan mtime+ukuran sama harus terdeteksi"


def test_compute_cloud_qc_wajib_cache_key_dan_tanpa_threshold():
    import inspect
    app = _app()
    params = inspect.signature(app.compute_cloud_qc.__wrapped__).parameters
    assert "min_valid_fraction" not in params, "slider tak boleh memicu baca ulang"
    assert "cache_key" in params
    assert params["cache_key"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["cache_key"].default is inspect.Parameter.empty, "harus wajib"
    assert "config_json" in params, "config yaml harus ikut key cache"


def test_pemanggil_qc_mengirim_config_dari_yaml():
    path = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py")
    src = open(path, encoding="utf-8").read()
    assert "load_cloud_mask_config(CLOUD_CONFIG_PATH).signature()" in src
    assert "CLOUD_CONFIG_PATH = os.path.join(_PROJECT_ROOT, \"configs\", \"exp_001.yaml\")" in src


def test_compute_cloud_qc_jalan_pada_berkas_kecil(tmp_path):
    """Uji asap jalur QC GUI: QA sidecar ber-nodata=0 harus dibaca sebagai fill."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    app = _app()
    st_path = tmp_path / "LC9_ST_B10.TIF"
    qa_path = tmp_path / "LC9_QA_PIXEL.TIF"
    prof = dict(driver="GTiff", height=32, width=32, count=1,
                crs="EPSG:4326", transform=from_origin(105.0, -5.4, 0.00027, 0.00027))
    dn = np.full((32, 32), 30000, dtype="uint16")
    dn[:4, :] = 0                                  # area fill
    with rasterio.open(st_path, "w", dtype="uint16", **prof) as d:
        d.write(dn, 1)
    qa = np.full((32, 32), 21824, dtype="uint16")  # clear
    qa[:4, :] = 1                                  # fill
    qa[4:8, :] = 0                                 # nodata sidecar -> harus fill
    with rasterio.open(qa_path, "w", dtype="uint16", nodata=0, **prof) as q:
        q.write(qa, 1)

    qc = app.compute_cloud_qc(str(st_path), cache_key=app._kunci_berkas(str(st_path)))
    assert qc["qa_available"] is True
    s = qc["summary"]
    assert s["valid_fraction"] < 1.0
    # 8 baris pertama tidak valid (4 fill + 4 nodata QA)
    assert s["invalid_pixels"] >= 32 * 8
    assert qc["temp_stats"]["n"] == s["valid_pixels"]
