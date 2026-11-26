"""Penjaga tabel CSV: angka di CSV harus berasal dari JSON, bukan ditulis manual.

Alasan: CSV dibuat untuk memudahkan pemeriksaan (audit C6), tetapi bila JSON berubah
dan CSV tidak diregenerasi, CSV menjadi angka basi yang tampak resmi — lebih berbahaya
daripada tidak ada CSV sama sekali. Tes ini membandingkan CSV dengan sumbernya.

Bila tes gagal: jalankan
    python backend/scripts/ekspor_tabel_csv.py
lalu periksa apakah perubahan angkanya memang dikehendaki.
"""
from __future__ import annotations

import csv
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "results", "exp_004")
JSON = os.path.join(DIR, "analisis_bab4.json")

skip_tanpa_artefak = pytest.mark.skipif(
    not os.path.exists(JSON), reason="analisis_bab4.json tidak ada (results/ di-.gitignore)")


def _muat_json() -> dict:
    with open(JSON, encoding="utf-8") as f:
        return json.load(f)


def _muat_csv(nama: str) -> list[dict]:
    path = os.path.join(DIR, nama)
    assert os.path.exists(path), f"{nama} belum dibuat — jalankan ekspor_tabel_csv.py"
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@skip_tanpa_artefak
@pytest.mark.parametrize("nama", [
    "tabel_4_2_perbandingan.csv",
    "tabel_4_3_wilcoxon.csv",
    "tabel_4_4_tekstur.csv",
    "tabel_4_5_per_tanggal.csv",
])
def test_csv_ada_dan_tidak_kosong(nama):
    baris = _muat_csv(nama)
    assert baris, f"{nama} kosong"


@skip_tanpa_artefak
def test_tabel_4_2_sama_dengan_json():
    d = _muat_json()
    baris = {r["metode"]: r for r in _muat_csv("tabel_4_2_perbandingan.csv")}
    for arch, v in d["per_arch"].items():
        label = v["label"]
        assert label in baris, f"{label} tidak ada di CSV"
        psnr_json = round(v["metrics"]["model"]["psnr_mean"], 3)
        assert float(baris[label]["psnr_mean"]) == psnr_json, (
            f"PSNR {label}: CSV {baris[label]['psnr_mean']} vs JSON {psnr_json}")
        if arch != "residual":  # baseline tidak punya delta
            delta_json = round(v["metrics"]["vs_bicubic"]["delta_mean"], 3)
            assert float(baris[label]["delta_vs_bicubic"]) == delta_json


@skip_tanpa_artefak
def test_tabel_4_3_sama_dengan_json():
    d = _muat_json()
    baris = {r["model"]: r for r in _muat_csv("tabel_4_3_wilcoxon.csv")}
    for v in d["per_arch"].values():
        w = v["metrics"]["vs_bicubic"]
        r = baris[v["label"]]
        assert int(r["n_win"]) == w["n_win"]
        assert int(r["n_lose"]) == w["n_lose"]
        assert float(r["rank_biserial"]) == round(w["rank_biserial"], 3)
        assert float(r["p_value"]) == float(f"{w['p_value']:.3e}")


@skip_tanpa_artefak
def test_tabel_4_5_sama_dengan_json():
    d = _muat_json()
    baris = {r["tanggal"]: r for r in _muat_csv("tabel_4_5_per_tanggal.csv")}
    assert set(baris) == set(d["per_date"]), "tanggal di CSV tidak sama dengan JSON"
    for tanggal, v in d["per_date"].items():
        assert int(baris[tanggal]["n_patch"]) == v["n"]
        assert float(baris[tanggal]["ResidualThermalSR"]) == round(v["residual"], 3)
        assert float(baris[tanggal]["delta_vs_bicubic"]) == round(v["delta_residual"], 3)


@skip_tanpa_artefak
def test_delta_per_tanggal_selalu_positif():
    """Klaim naskah §4.4/§5.1: selisih positif di kelima tanggal uji."""
    baris = _muat_csv("tabel_4_5_per_tanggal.csv")
    negatif = [r["tanggal"] for r in baris if float(r["delta_vs_bicubic"]) <= 0]
    assert not negatif, f"ada tanggal dengan delta tidak positif: {negatif}"
