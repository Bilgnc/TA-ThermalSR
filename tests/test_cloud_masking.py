"""Test cloud masking QA_PIXEL (Landsat C2 L2) + integrasinya.

Fokus: memastikan piksel awan/fill TIDAK pernah diperlakukan sebagai suhu
valid, mask tidak diubah menjadi nol, dan fallback tanpa QA jujur.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))

from src.data.cloud_masking import (  # noqa: E402
    GEE_QA_BITMASK, QA_PIXEL_BITS, CloudMaskConfig, apply_mask,
    build_landsat_c2_valid_mask, decode_qa_pixel, decode_qa_radsat,
    gee_qa_mask_summary, masked_statistics, patch_valid_fractions,
    reject_low_valid_patches, select_patch_origins, summarize_mask,
    temporal_median_composite,
)
from src.data.preprocessing import load_landsat_st_from_array  # noqa: E402


def _qa(*flags: str, shape=(1, 1)) -> np.ndarray:
    val = 0
    for f in flags:
        val |= 1 << QA_PIXEL_BITS[f]
    return np.full(shape, val, dtype=np.uint16)


# --------------------------------------------------------------------------- #
#  A. Decode bit
# --------------------------------------------------------------------------- #
def test_decode_qa_pixel_semua_bit():
    """Setiap bit QA_PIXEL ter-decode pada posisinya sendiri."""
    qa = np.array([[1 << bit for bit in range(8)]], dtype=np.uint16)
    dec = decode_qa_pixel(qa)
    assert set(dec) == set(QA_PIXEL_BITS)
    for bit, name in enumerate(["fill", "dilated_cloud", "cirrus", "cloud",
                                "cloud_shadow", "snow", "clear", "water"]):
        assert bool(dec[name][0, bit]) is True, name
        # hanya satu piksel yang menyala untuk flag ini
        assert int(dec[name].sum()) == 1, name


def test_decode_qa_pixel_bit_terpisah_tidak_saling_tercampur():
    qa = np.zeros((1, 3), dtype=np.uint16)
    qa[0, 0] = 0                                   # semua bersih
    qa[0, 1] = (1 << QA_PIXEL_BITS["cloud"])       # awan
    qa[0, 2] = (1 << QA_PIXEL_BITS["cloud"]) | (1 << QA_PIXEL_BITS["cloud_shadow"])
    dec = decode_qa_pixel(qa)
    assert dec["cloud"].tolist() == [[False, True, True]]
    assert dec["cloud_shadow"].tolist() == [[False, False, True]]
    assert dec["cirrus"].tolist() == [[False, False, False]]


def test_decode_qa_pixel_flag_tidak_dikenal_error():
    with pytest.raises(ValueError):
        decode_qa_pixel(np.zeros((2, 2), np.uint16), bits=["awan_aja"])


def test_decode_qa_radsat_tir1():
    qa = np.array([[0, 1 << 8, 1 << 1]], dtype=np.uint16)   # TIR1 sat, terrain occ
    dec = decode_qa_radsat(qa)
    assert dec["saturation_tir1"].tolist() == [[False, True, False]]
    assert dec["terrain_occlusion"].tolist() == [[False, False, True]]


# --------------------------------------------------------------------------- #
#  B. Valid mask: eksklusi lengkap
# --------------------------------------------------------------------------- #
def test_valid_mask_mengecualikan_cloud_cirrus_shadow_fill():
    qa = np.array([[
        _qa("clear")[0, 0],
        _qa("cloud")[0, 0],
        _qa("cirrus")[0, 0],
        _qa("cloud_shadow")[0, 0],
        _qa("dilated_cloud")[0, 0],
        _qa("fill")[0, 0],
    ]], dtype=np.uint16)
    st = np.full(qa.shape, 30000.0, dtype=np.float32)
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st)
    assert valid.tolist() == [[True, False, False, False, False, False]]
    assert info["source"] == "qa_pixel"
    assert info["qa_available"] is True
    assert info["valid_fraction"] == pytest.approx(1 / 6)
    for name in ("cloud", "cirrus", "cloud_shadow", "dilated_cloud", "fill"):
        assert info["flags"][name]["count"] == 1


def test_snow_default_tidak_dimask_tapi_bisa_dinyalakan():
    qa = _qa("clear", shape=(1, 2))
    qa[0, 0] = 0
    qa[0, 1] = (1 << QA_PIXEL_BITS["snow"]) | (1 << QA_PIXEL_BITS["clear"])
    st = np.full(qa.shape, 30000.0, dtype=np.float32)
    valid_default, _ = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st)
    assert valid_default.all(), "snow tidak boleh dimask dengan default Indonesia"
    valid_snow, info = build_landsat_c2_valid_mask(
        qa_pixel=qa, st_b10=st, config=CloudMaskConfig(mask_snow=True))
    assert not valid_snow[0, 1]
    assert info["flags"]["snow"]["count"] == 1


def test_st_b10_fill_dn_nol_dan_nan_tidak_valid():
    qa = _qa("clear", shape=(1, 3))
    st = np.array([[30000.0, 0.0, np.nan]], dtype=np.float32)
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st)
    assert valid.tolist() == [[True, False, False]]
    assert info["flags"]["dn_invalid"]["count"] == 2


def test_mask_dn_nol_pakai_nodata_eksplisit():
    qa = _qa("clear", shape=(1, 2))
    st = np.array([[1.0, -9999.0]], dtype=np.float32)
    valid, _ = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st, nodata=-9999.0)
    assert valid.tolist() == [[True, False]]


def test_radsat_saturasi_ditandai_dan_dilaporkan():
    qa = _qa("clear", shape=(1, 2))
    st = np.full(qa.shape, 30000.0, dtype=np.float32)
    rad = np.array([[0, 1 << 8]], dtype=np.uint16)     # saturation TIR1
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st, qa_radsat=rad)
    assert valid.tolist() == [[True, False]]
    assert info["flags"]["radsat_saturation_tir1"]["count"] == 1


def test_bentuk_tidak_cocok_error():
    with pytest.raises(ValueError):
        build_landsat_c2_valid_mask(qa_pixel=np.zeros((2, 2), np.uint16),
                                    st_b10=np.zeros((3, 3), np.float32))


def test_butuh_minimal_satu_input():
    with pytest.raises(ValueError):
        build_landsat_c2_valid_mask()


# --------------------------------------------------------------------------- #
#  C. Fallback tanpa QA_PIXEL (jujur)
# --------------------------------------------------------------------------- #
def test_fallback_tanpa_qa_memberi_peringatan_jujur():
    st = np.array([[30000.0, 0.0], [np.nan, 29500.0]], dtype=np.float32)
    valid, info = build_landsat_c2_valid_mask(st_b10=st)
    assert info["qa_available"] is False
    assert info["source"] == "st_b10_only"
    assert valid.tolist() == [[True, False], [False, True]]
    assert any("QA_PIXEL tidak tersedia" in n for n in info["notes"])
    # awan TIDAK boleh diklaim dimask
    assert "cloud" not in info["flags"]


def test_cloud_mask_disabled_hanya_validitas_dn():
    qa = _qa("cloud", shape=(1, 1))
    st = np.full(qa.shape, 30000.0, dtype=np.float32)
    valid, info = build_landsat_c2_valid_mask(
        qa_pixel=qa, st_b10=st, config=CloudMaskConfig(enabled=False))
    assert valid.all()
    assert any("enabled=false" in n for n in info["notes"])


# --------------------------------------------------------------------------- #
#  D. apply_mask / statistik: tidak ada nol palsu
# --------------------------------------------------------------------------- #
def test_apply_mask_pakai_nan_bukan_nol():
    temp = np.array([[25.0, 25.0], [25.0, 25.0]], dtype=np.float32)
    valid = np.array([[True, False], [True, True]])
    out = apply_mask(temp, valid)
    assert np.isnan(out[0, 1])
    assert not np.any(out[~valid] == 0.0)
    assert out[0, 0] == pytest.approx(25.0)


def test_masked_statistics_hanya_piksel_valid():
    temp = np.array([[10.0, 1000.0], [20.0, -500.0]], dtype=np.float32)
    valid = np.array([[True, False], [True, False]])
    s = masked_statistics(temp, valid)
    assert s["n"] == 2
    assert s["min"] == pytest.approx(10.0)
    assert s["max"] == pytest.approx(20.0)
    assert s["mean"] == pytest.approx(15.0)


def test_apply_mask_bentuk_tidak_cocok_error():
    with pytest.raises(ValueError):
        apply_mask(np.zeros((2, 2), np.float32), np.zeros((3, 3), bool))


# --------------------------------------------------------------------------- #
#  E. Statistik & rejeksi patch
# --------------------------------------------------------------------------- #
def test_summarize_mask_fraksi():
    valid = np.array([[True, True], [False, False]])
    flags = {"fill": {"mask": np.zeros((2, 2), bool), "count": 0},
             "cloud": {"mask": np.array([[False, False], [True, False]]), "count": 1}}
    s = summarize_mask(valid, flags)
    assert s["n_pixels"] == 4
    assert s["valid_fraction"] == pytest.approx(0.5)
    assert s["cloud_related_pixels"] == 1
    assert s["flags"]["cloud"]["count"] == 1


def test_patch_valid_fractions_dan_rejeksi():
    valid = np.zeros((16, 16), dtype=bool)
    valid[:, :8] = True                      # separuh kiri valid
    frac = patch_valid_fractions(valid, patch_size=8)
    assert frac.shape == (2, 2)
    assert frac[0, 0] == pytest.approx(1.0)
    assert frac[0, 1] == pytest.approx(0.0)

    rep = reject_low_valid_patches(valid, patch_size=8, min_valid_fraction=0.80)
    assert rep["n_patches"] == 4
    assert rep["accepted"] == 2
    assert rep["rejected"] == 2

    rows, cols = select_patch_origins(valid, patch_size=8, min_valid_fraction=0.80)
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(0, 0), (8, 0)]


def test_rejeksi_patch_ambang_ketat_menolak_semua():
    valid = np.ones((16, 16), dtype=bool)
    valid[0, 0] = False                      # 1/256 piksel tidak valid per patch
    rep = reject_low_valid_patches(valid, patch_size=16, min_valid_fraction=1.0)
    assert rep["accepted"] == 0 and rep["rejected"] == 1


# --------------------------------------------------------------------------- #
#  F. Integrasi preprocessing (array)
# --------------------------------------------------------------------------- #
def test_preprocessing_array_nan_di_luar_mask():
    dn = np.full((1, 4), 30000.0, dtype=np.float32)
    qa = _qa("clear", shape=(1, 4))
    qa[0, 2] = 1 << QA_PIXEL_BITS["cloud"]
    temp_c, valid, info = load_landsat_st_from_array(dn, qa_pixel=qa)
    assert bool(valid[0, 2]) is False
    assert np.isnan(temp_c[0, 2]), "piksel awan tidak boleh punya nilai suhu"
    assert info["temperature_stats_valid_only"]["n"] == 3
    assert info["temperature_stats_valid_only"]["max"] < 60.0


def test_preprocessing_array_tanpa_qa_hanya_dn():
    dn = np.array([[30000.0, 0.0]], dtype=np.float32)
    temp_c, valid, info = load_landsat_st_from_array(dn)
    assert info["qa_available"] is False
    assert np.isnan(temp_c[0, 1])
    assert info["notes"]


# --------------------------------------------------------------------------- #
#  G. Config dari YAML
# --------------------------------------------------------------------------- #
def test_config_from_yaml_exp_001():
    import yaml
    path = os.path.join(PROJECT_ROOT, "configs", "exp_001.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cm = CloudMaskConfig.from_dict(cfg["cloud_mask"])
    assert cm.enabled is True
    assert cm.source == "qa_pixel"
    assert cm.mask_snow is False
    assert cm.minimum_valid_fraction_per_patch == pytest.approx(0.80)
    assert cm.temporal_composite_enabled is False
    assert cm.temporal_composite_status == "PENDING_SUPERVISOR_APPROVAL"
    assert cm.active_bits == ("fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow")
    d = cm.to_dict()
    assert d["qa_bitmask"] == GEE_QA_BITMASK


# --------------------------------------------------------------------------- #
#  H. Temporal composite (label, bukan rekonstruksi)
# --------------------------------------------------------------------------- #
def test_temporal_median_composite_butuh_label_dan_min_obs():
    a = np.array([[10.0, 10.0], [np.nan, np.nan]], dtype=np.float32)
    b = np.array([[np.nan, np.nan], [20.0, 20.0]], dtype=np.float32)
    ma = np.isfinite(a)
    mb = np.isfinite(b)
    comp, n_obs, info = temporal_median_composite([a, b], [ma, mb], method="median")
    assert info["label"] == "temporal composite"
    assert info["status"] == "PENDING_SUPERVISOR_APPROVAL"
    assert comp[0, 0] == pytest.approx(10.0)
    assert comp[1, 0] == pytest.approx(20.0)
    assert n_obs.tolist() == [[1, 1], [1, 1]]

    # piksel tanpa observasi → NaN, bukan tebakan
    comp2, _, _ = temporal_median_composite([a, b], [ma, mb], min_observations=2)
    assert np.isnan(comp2).all()


def test_temporal_composite_validasi_input():
    with pytest.raises(ValueError):
        temporal_median_composite([], [])
    with pytest.raises(ValueError):
        temporal_median_composite([np.zeros((2, 2))], [],
                                  method="median")
    with pytest.raises(ValueError):
        temporal_median_composite([np.zeros((2, 2), np.float32)],
                                  [np.ones((2, 2), bool)], method="inpainting")


# --------------------------------------------------------------------------- #
#  I. Aturan mask GEE (dapat diuji tanpa jaringan)
# --------------------------------------------------------------------------- #
def test_gee_mask_summary_sesuai_definisi():
    s = gee_qa_mask_summary()
    assert s["qa_band"] == "QA_PIXEL"
    assert s["bitmask"] == GEE_QA_BITMASK
    names = [b["name"] for b in s["bits"]]
    assert names == ["fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow"]
    assert "ST_B10" in s["st_bands"]


def test_export_java_gee_impor_tanpa_ee_initialize():
    """Skrip ekspor harus bisa diimpor (fungsi masker tersedia) tanpa auth GEE."""
    import importlib.util
    path = os.path.join(PROJECT_ROOT, "backend", "scripts", "export_java_gee.py")
    spec = importlib.util.spec_from_file_location("export_java_gee_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "build_masked_landsat_image")
    assert hasattr(mod, "export_landsat")
    assert mod.gee_qa_mask_summary()["bitmask"] == GEE_QA_BITMASK


# --------------------------------------------------------------------------- #
#  J. Evaluator & validator
# --------------------------------------------------------------------------- #
def test_evaluator_mask_mengabaikan_piksel_tidak_valid():
    from src.evaluation.evaluator import calculate_metrics
    rng = np.random.default_rng(3)
    tgt = rng.random((32, 32)).astype(np.float32)
    pred = tgt.copy()
    pred[:16, :] = 0.0                                  # separuh rusak
    mask = np.ones((32, 32), bool)
    mask[:16, :] = False                                 # area rusak di-mask
    m_all = calculate_metrics(pred, tgt, methods=("mae",), data_range=1.0)
    m_msk = calculate_metrics(pred, tgt, methods=("mae",), data_range=1.0,
                              valid_mask=mask)
    assert m_all["MAE"] > 0.1
    assert m_msk["MAE"] == pytest.approx(0.0, abs=1e-6)


def test_evaluator_mask_bentuk_salah_error():
    from src.evaluation.evaluator import calculate_metrics
    with pytest.raises(ValueError):
        calculate_metrics(np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32),
                          methods=("mae",), valid_mask=np.ones((2, 2), bool))


def _write_geotiff(path, bands, descriptions, dtype="uint16"):
    import rasterio
    from rasterio.transform import from_origin
    h, w = bands[0].shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w,
                       count=len(bands), dtype=dtype, crs="EPSG:4326",
                       transform=from_origin(106.0, -6.5, 0.000269, 0.000269)) as dst:
        for i, b in enumerate(bands, 1):
            dst.write(b, i)
            dst.set_band_description(i, descriptions[i - 1])
    return path


def test_validator_beri_warning_cloud_qa_missing(tmp_path):
    from src.data.upload_validator import validate_landsat_upload
    st = np.full((32, 32), 30000, dtype=np.uint16)
    p = _write_geotiff(str(tmp_path / "scene_ST_B10.tif"), [st], ["ST_B10"])
    rep = validate_landsat_upload(p)
    codes = {f.code for f in rep.findings}
    assert "CLOUD_QA_MISSING" in codes
    assert rep.summary["cloud_qa"]["qa_available"] is False
    assert rep.summary["training_suitability"] == "usable_with_warning_no_qa"
    # tidak boleh ada klaim cloud-free
    assert not any("cloud-free" in (f.title + f.detail).lower()
                   for f in rep.findings if f.level == "info")


def test_validator_qa_present_dan_tidak_layak_training(tmp_path):
    from src.data.upload_validator import validate_landsat_upload
    st = np.full((32, 32), 30000, dtype=np.uint16)
    qa = np.full((32, 32), 1 << QA_PIXEL_BITS["cloud"], dtype=np.uint16)  # semua awan
    p = _write_geotiff(str(tmp_path / "scene_qa_ST_B10.tif"), [st, qa],
                       ["ST_B10", "QA_PIXEL"])
    rep = validate_landsat_upload(p)
    codes = {f.code for f in rep.findings}
    assert "CLOUD_QA_PRESENT" in codes
    assert "NOT_SUITABLE_FOR_TRAINING" in codes
    assert rep.summary["cloud_qa"]["cloud_valid_fraction"] == pytest.approx(0.0)


def test_validator_qa_present_sebagian_valid(tmp_path):
    from src.data.upload_validator import validate_landsat_upload
    st = np.full((32, 32), 30000, dtype=np.uint16)
    qa = np.zeros((32, 32), dtype=np.uint16)
    qa[:4, :] = 1 << QA_PIXEL_BITS["cloud"]          # 12,5% awan
    p = _write_geotiff(str(tmp_path / "scene_ok_ST_B10.tif"), [st, qa],
                       ["ST_B10", "QA_PIXEL"])
    rep = validate_landsat_upload(p)
    codes = {f.code for f in rep.findings}
    assert "CLOUD_QA_PRESENT" in codes
    assert "NOT_SUITABLE_FOR_TRAINING" not in codes
    assert rep.summary["cloud_qa"]["cloud_valid_fraction"] == pytest.approx(0.875, abs=1e-6)
    assert rep.summary["training_suitability"] == "usable_with_qa"


# --------------------------------------------------------------------------- #
#  K. Dataset membawa mask (bila ada) & loss bermask
# --------------------------------------------------------------------------- #
def test_dataset_dan_loss_membawa_mask(tmp_path):
    import torch
    from src.data.cached_dataset import CachedThermalSRDataset
    from src.models.residual_thermal_sr import ThermalSRLoss

    root = tmp_path
    for split in ("val",):
        for sub in ("hr", "lr", "mask"):
            os.makedirs(os.path.join(str(root), split, sub), exist_ok=True)
    name = "patch_a"
    hr = np.full((96, 96), 25.0, dtype=np.float32)
    hr[:10, :] = np.nan                      # piksel tidak valid tetap NaN
    lr = np.full((24, 24), 25.0, dtype=np.float32)
    msk = np.ones((96, 96), dtype=np.uint8)
    msk[:10, :] = 0
    np.save(os.path.join(str(root), "val", "hr", f"{name}.npy"), hr)
    np.save(os.path.join(str(root), "val", "lr", f"{name}.npy"), lr)
    np.save(os.path.join(str(root), "val", "mask", f"{name}.npy"), msk)

    ds = CachedThermalSRDataset(root_dir=str(root), split="val", normalize=False)
    sample = ds[0]
    assert "mask" in sample
    assert float(sample["mask"].sum()) == pytest.approx(96 * 86)
    assert torch.isnan(sample["hr"]).any()

    # loss bermask: piksel NaN di luar mask tidak boleh merusak loss
    loss_fn = ThermalSRLoss(w_mae=1.0, w_mse=1.0, w_grad=0.0)
    pred = torch.full((1, 1, 96, 96), 25.0)
    tgt = sample["hr"].unsqueeze(0)
    mask = sample["mask"].unsqueeze(0)
    loss_masked = loss_fn(pred, tgt, mask)
    loss_unmasked = loss_fn(pred, tgt)
    assert torch.isfinite(loss_masked)
    assert float(loss_masked) == pytest.approx(0.0, abs=1e-6)
    assert not torch.isfinite(loss_unmasked)      # tanpa mask, NaN bocor → alasan mask wajib

def test_cloud_related_pakai_union_bukan_penjumlahan():
    """Regresi 2026-10-28: bit QA_PIXEL tumpang-tindih -> jangan dijumlahkan.

    Satu piksel bisa berstatus cloud sekaligus shadow/cirrus. Penjumlahan
    count per-flag melebih-hitung; yang benar adalah gabungan (OR) mask.
    """
    from src.data.cloud_masking import summarize_mask

    a = np.zeros((10, 10), dtype=bool); a[:5, :] = True      # 50 px
    b = np.zeros((10, 10), dtype=bool); b[3:8, :] = True     # 50 px, 20 tumpang-tindih
    valid = ~(a | b)
    flags = {
        "cloud": {"mask": a, "count": int(a.sum())},
        "cloud_shadow": {"mask": b, "count": int(b.sum())},
    }
    s = summarize_mask(valid, flags)
    assert int((a | b).sum()) == 80
    assert s["cloud_related_pixels"] == 80, "harus union, bukan 100"
    assert s["cloud_related_pixels"] < int(a.sum()) + int(b.sum())
    assert s["cloud_related_method"] == "union"

    # cadangan: pemanggil hanya memberi angka -> penjumlahan, tapi ditandai
    s2 = summarize_mask(valid, {"cloud": 50, "cloud_shadow": 50})
    assert s2["cloud_related_pixels"] == 100
    assert s2["cloud_related_method"] == "sum_counts_fallback"


def test_cloud_related_union_partial_bila_sebagian_flag_tanpa_mask():
    from src.data.cloud_masking import summarize_mask
    a = np.zeros((8, 8), dtype=bool); a[:4] = True
    s = summarize_mask(~a, {"cloud": {"mask": a, "count": 32}, "cirrus": 4})
    assert s["cloud_related_method"] == "union_partial"
    assert s["cloud_related_pixels"] == 32


def test_decode_qa_pixel_nan_dibaca_sebagai_fill():
    """Regresi 2026-10-28: QA float berisi NaN dulu jadi 0 lalu terbaca clear."""
    from src.data.cloud_masking import QA_PIXEL_BITS, decode_qa_pixel

    assert "fill" in QA_PIXEL_BITS
    qa = np.array([[np.nan, 21824.0, 0.0, np.inf]], dtype=np.float32)
    d = decode_qa_pixel(qa)
    assert bool(d["fill"][0, 0]), "NaN harus dianggap fill (tidak valid)"
    assert not bool(d["fill"][0, 2]), "0 = clear menurut konvensi proyek (QA asli tak pernah 0)"
    assert bool(d["fill"][0, 3]), "Inf harus dianggap fill"
    assert not bool(d["fill"][0, 1]), "nilai QA sah tidak boleh jadi fill"
    assert not bool(d["cloud"][0, 1]), "21824 = clear, bukan cloud"


def test_build_mask_dengan_qa_nan_menghasilkan_piksel_invalid():
    from src.data.cloud_masking import QA_PIXEL_BITS, build_landsat_c2_valid_mask
    qa = np.full((6, 6), 21824, dtype=np.float32)     # semua clear
    qa[2, 2] = np.nan                                  # satu piksel tanpa QA
    st = np.full((6, 6), 30000, dtype=np.uint16)
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st)
    assert not bool(valid[2, 2]), "piksel NaN harus invalid"
    assert info["valid_pixels"] == 35


def test_union_menolak_mask_berbeda_bentuk():
    """Guard 2026-10-28: np.logical_or pada bentuk beda bisa salah diam-diam."""
    from src.data.cloud_masking import summarize_mask
    valid = np.ones((10, 10), dtype=bool)
    a = np.ones((5, 5), dtype=bool)
    with pytest.raises(ValueError, match="bentuk mask flag"):
        summarize_mask(valid, {"cloud": {"mask": a, "count": 25}})


def test_nan_qa_invalid_meski_bit_fill_tidak_didecode():
    """Celah yang ditemukan audit Babak 4: penanganan NaN jangan bergantung config."""
    from src.data.cloud_masking import CloudMaskConfig, build_landsat_c2_valid_mask
    qa = np.full((4, 4), 21824, dtype=np.float32)
    qa[1, 1] = np.nan
    st = np.full((4, 4), 30000, dtype=np.uint16)
    cfg = CloudMaskConfig(mask_fill=False)      # bit 'fill' tidak ikut di-decode
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=st, config=cfg)
    assert not bool(valid[1, 1]), "NaN harus invalid walau mask_fill=False"
    assert info["flags"]["qa_nonfinite"]["count"] == 1


def test_kunci_asing_diperingatkan_dan_strict_menolak():
    """Langkah 2: salah ketik di yaml tidak boleh hilang diam-diam."""
    from src.data.cloud_masking import CloudMaskConfig

    with pytest.warns(UserWarning, match="mask_cloudd"):
        cfg = CloudMaskConfig.from_dict({"mask_cloudd": False})
    assert cfg.mask_cloud is True, "kunci asing tidak boleh mengubah default"

    with pytest.raises(ValueError, match="mask_cloudd"):
        CloudMaskConfig.from_dict({"mask_cloudd": False}, strict=True)


def test_yaml_exp_001_sama_dengan_default_dan_bisa_strict():
    from src.data.cloud_masking import CloudMaskConfig, load_cloud_mask_config

    path = os.path.join(os.path.dirname(__file__), "..", "configs", "exp_001.yaml")
    cfg = load_cloud_mask_config(path, strict=True)      # tanpa kunci asing
    assert cfg.signature() == CloudMaskConfig().signature(), \
        "yaml exp_001 harus setara default; kalau tidak, angka QC berubah"


def test_signature_tanpa_field_turunan():
    from src.data.cloud_masking import CloudMaskConfig

    sig = CloudMaskConfig().signature()
    assert "qa_bitmask" not in sig and "active_bits" not in sig
    assert "minimum_valid_fraction_per_patch" in sig


def test_radsat_default_identik_dengan_perilaku_lama():
    """D.4: default harus memask tiga bit seperti sebelum pemisahan."""
    from src.data.cloud_masking import CloudMaskConfig
    cfg = CloudMaskConfig()
    assert cfg.radsat_bits == ("saturation_tir1", "terrain_occlusion", "dropped")
    assert CloudMaskConfig(mask_radsat_saturation=False).radsat_bits == ()


def test_radsat_bisa_diatur_per_bit():
    from src.data.cloud_masking import CloudMaskConfig
    cfg = CloudMaskConfig(mask_radsat_terrain=False)
    assert "terrain_occlusion" not in cfg.radsat_bits
    assert "saturation_tir1" in cfg.radsat_bits and "dropped" in cfg.radsat_bits
    cfg2 = CloudMaskConfig(mask_radsat_saturation=False, mask_radsat_tir1=True)
    assert cfg2.radsat_bits == ("saturation_tir1",)


def test_build_mask_hanya_memask_bit_radsat_yang_dipilih():
    from src.data.cloud_masking import (QA_RADSAT_BITS, CloudMaskConfig,
                                        build_landsat_c2_valid_mask)
    st = np.full((4, 4), 30000, dtype=np.uint16)
    rad = np.zeros((4, 4), dtype=np.uint16)
    rad[1, 1] = 1 << QA_RADSAT_BITS["terrain_occlusion"]   # hanya terrain
    rad[2, 2] = 1 << QA_RADSAT_BITS["saturation_tir1"]     # hanya saturasi TIR-1

    cfg = CloudMaskConfig(mask_radsat_terrain=False)       # terrain TIDAK dimask
    valid, info = build_landsat_c2_valid_mask(qa_radsat=rad, st_b10=st, config=cfg)
    assert bool(valid[1, 1]), "terrain diabaikan -> piksel tetap valid"
    assert not bool(valid[2, 2]), "saturasi TIR-1 tetap dimask"
    assert info["flags"]["radsat_terrain_occlusion"]["count"] == 1, \
        "flag tetap dicatat walau tidak dimask"
