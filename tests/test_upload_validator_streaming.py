"""Regresi validator Landsat streaming tanpa menjalankan oracle pada scene utuh."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from src.data import upload_validator as validator  # noqa: E402
from src.data.cloud_masking import build_landsat_c2_valid_mask, summarize_mask  # noqa: E402


def _write_geotiff(path: Path, bands: list[np.ndarray], descriptions: list[str], *,
                   nodata=None, tags: dict[str, str] | None = None) -> Path:
    """Tulis GeoTIFF kecil di direktori pytest; tidak pernah menyentuh dataset."""
    import rasterio
    from rasterio.transform import from_origin

    height, width = bands[0].shape
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width, count=len(bands),
        dtype=str(bands[0].dtype), nodata=nodata, crs="EPSG:4326",
        transform=from_origin(106.0, -6.5, 0.000269, 0.000269),
    ) as dst:
        for index, band in enumerate(bands, 1):
            dst.write(band, index)
            dst.set_band_description(index, descriptions[index - 1])
        if tags:
            dst.update_tags(**tags)
    return path


def _sama_nan(a, b) -> bool:
    """Bandingkan laporan secara exact, kecuali NaN dianggap sama dengan NaN.

    Laporan bisa memuat NaN yang sah (mis. dn_range pada berkas float yang
    berisi NaN). `nan != nan` membuat dict equality gagal walau isinya identik,
    jadi perbandingan dilakukan rekursif dengan aturan itu.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_sama_nan(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_sama_nan(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
    return a == b


def _legacy_pixel_statistics(src, scale: float, offset: float):
    """Oracle array-penuh, dipakai hanya untuk crop/sintetis berukuran kecil."""
    data = src.read(1)
    return validator._landsat_statistics_from_array(data, src.nodata, scale, offset)


def _legacy_cloud_summary(st_src, qa_src, qa_band_idx: int, config):
    """Jalur QA lama; sengaja dilarang menerima scene produksi penuh di tes."""
    qa = qa_src.read(qa_band_idx)
    st = st_src.read(1)
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st, config=config)
    return summarize_mask(valid, info["flags"])


def _assert_streaming_matches_legacy(path: Path, monkeypatch) -> None:
    """Bandingkan report final, bukan hanya statistik antara, secara exact."""
    streamed = validator.validate_landsat_upload(str(path)).as_dict()
    with monkeypatch.context() as legacy:
        legacy.setattr(validator, "_collect_landsat_statistics", _legacy_pixel_statistics)
        legacy.setattr(validator, "_summarize_cloud_qa_streaming", _legacy_cloud_summary)
        full_array_oracle = validator.validate_landsat_upload(str(path)).as_dict()
    assert _sama_nan(streamed, full_array_oracle)


@pytest.mark.parametrize(("scene_index", "size"), [(0, 2048), (1, 4096), (2, 2048)])
def test_crop_scene_nyata_streaming_identik_dengan_oracle(
    tmp_path, monkeypatch, scene_index, size
):
    """Oracle membaca crop temporary, tidak pernah raster mentah 37.108 x 13.486."""
    import rasterio
    from rasterio.windows import Window

    scenes = sorted((PROJECT_ROOT / "dataset" / "raw" / "landsat_java").glob("*_ST_B10.tif"))
    if len(scenes) < 3:
        pytest.skip("butuh minimal tiga scene nyata Landsat Java")
    source = scenes[scene_index]
    crop_path = tmp_path / f"crop_{size}_ST_B10.tif"

    with rasterio.open(source) as src:
        height, width = min(size, src.height), min(size, src.width)
        row_off = max(0, (src.height - height) // 2)
        col_off = max(0, (src.width - width) // 2)
        window = Window(col_off, row_off, width, height)
        profile = src.profile.copy()
        profile.update(height=height, width=width, count=1,
                       transform=src.window_transform(window))
        data = src.read(1, window=window)
        tags, description = src.tags(), src.descriptions[0]

    with rasterio.open(crop_path, "w", **profile) as dst:
        dst.write(data, 1)
        if description:
            dst.set_band_description(1, description)
        dst.update_tags(**tags)

    _assert_streaming_matches_legacy(crop_path, monkeypatch)


def test_percentile_batas_exact_streaming_identik(tmp_path, monkeypatch):
    """p99=1000 dan p1/p99=200/400 tidak boleh berubah oleh pemblokkan."""
    shape = (1200, 1300)  # melintasi batas jendela 1024 px pada kedua sumbu
    exactly_1000 = np.full(shape, 1000, dtype=np.uint16)
    exactly_1000.flat[-10_000:] = 1001  # <1%, sehingga p99 tetap tepat 1000
    path_1000 = _write_geotiff(tmp_path / "p99_1000_ST_B10.tif", [exactly_1000], ["ST_B10"])
    _assert_streaming_matches_legacy(path_1000, monkeypatch)
    assert validator.validate_landsat_upload(str(path_1000)).summary["unit_guess"] == "unknown"

    kelvin = np.full(shape, 300, dtype=np.uint16)
    kelvin.flat[:20_000] = 200
    kelvin.flat[-20_000:] = 400
    kelvin_path = _write_geotiff(tmp_path / "p1_200_p99_400_ST_B10.tif", [kelvin], ["ST_B10"])
    _assert_streaming_matches_legacy(kelvin_path, monkeypatch)
    assert validator.validate_landsat_upload(str(kelvin_path)).summary["unit_guess"] == "kelvin"


def test_nodata_dan_nan_streaming_identik(tmp_path, monkeypatch):
    """NoData=0 dan NaN harus tetap memiliki report yang persis sama."""
    thermal = np.full((1200, 1300), 30_000.0, dtype=np.float32)
    thermal[::23, ::17] = 0.0
    thermal[::29, ::19] = np.nan
    path = _write_geotiff(tmp_path / "nan_nodata_ST_B10.tif", [thermal], ["ST_B10"], nodata=0)
    _assert_streaming_matches_legacy(path, monkeypatch)


def test_qa_sidecar_nodata_nol_streaming_identik(tmp_path, monkeypatch):
    """Sidecar QA + NoData nol mencakup jendela bersebelahan dan flag tumpang tindih."""
    from src.data.cloud_masking import QA_PIXEL_BITS

    thermal = np.full((1200, 1300), 30_000, dtype=np.uint16)
    thermal[:25, :25] = 0
    qa = np.zeros_like(thermal)
    qa[950:1100, 900:1150] = 1 << QA_PIXEL_BITS["cloud"]
    qa[1000:1150, 1000:1250] |= 1 << QA_PIXEL_BITS["cloud_shadow"]
    path = _write_geotiff(tmp_path / "sidecar_ST_B10.tif", [thermal], ["ST_B10"], nodata=0)
    _write_geotiff(tmp_path / "sidecar_QA_PIXEL.tif", [qa], ["QA_PIXEL"], nodata=0)
    _assert_streaming_matches_legacy(path, monkeypatch)


def test_qa_multiband_union_per_jendela_identik(tmp_path, monkeypatch):
    """Union cloud dihitung lokal lalu dijumlahkan karena jendela tak tumpang-tindih."""
    from src.data.cloud_masking import QA_PIXEL_BITS
    import rasterio

    thermal = np.full((1200, 1300), 30_000, dtype=np.uint16)
    qa = np.zeros_like(thermal)
    qa[950:1100, 900:1150] = 1 << QA_PIXEL_BITS["cloud"]
    qa[1000:1150, 1000:1250] |= 1 << QA_PIXEL_BITS["cloud_shadow"]
    path = _write_geotiff(tmp_path / "multiband_ST_B10.tif", [thermal, qa],
                          ["ST_B10", "QA_PIXEL"], nodata=0)

    with rasterio.open(path) as src:
        streamed = validator._summarize_cloud_qa_streaming(src, src, 2, None)
    with rasterio.open(path) as src:
        legacy = _legacy_cloud_summary(src, src, 2, None)
    assert _sama_nan(streamed, legacy)
    assert streamed["cloud_related_pixels"] < (
        streamed["flags"]["cloud"]["count"]
        + streamed["flags"]["cloud_shadow"]["count"]
    )
    _assert_streaming_matches_legacy(path, monkeypatch)
