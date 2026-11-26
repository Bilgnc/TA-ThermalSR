"""Penjaga laporan multi-seed: angka di dokumen harus sama dengan artefak.

Tujuan: dokumen `docs/hasil_multi_seed_20261126.md` dan naskah tidak boleh memuat
angka yang berbeda dari `results/exp_004/multi_seed.json`. Kesalahan seperti itu
tidak terlihat saat membaca dan tidak tertangkap tes gambar.
"""
from __future__ import annotations

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "results", "exp_004", "multi_seed.json")
DOK = os.path.join(ROOT, "docs", "hasil_multi_seed_20261126.md")
NASKAH = os.path.join(ROOT, "Obsidian", "10_Paper", "Laporan TA - LENGKAP (Dataset EE).md")

skip_tanpa_artefak = pytest.mark.skipif(
    not os.path.exists(MS), reason="results/exp_004/multi_seed.json tidak ada")


def _baca(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


@skip_tanpa_artefak
def test_artefak_memuat_tiga_seed_berbeda():
    d = json.loads(_baca(MS))
    assert d["n_seed"] >= 3, f"seed yang dilaporkan hanya {d['n_seed']}"
    assert len(set(d["seeds"])) == d["n_seed"], "seed duplikat"
    assert len({r["psnr"] for r in d["per_seed"]}) == d["n_seed"], \
        "PSNR identik di semua seed — kemungkinan checkpoint tidak berbeda"


@skip_tanpa_artefak
def test_rerata_dan_simpangan_baku_konsisten_dengan_per_seed():
    d = json.loads(_baca(MS))
    ps = [r["psnr"] for r in d["per_seed"]]
    rerata = sum(ps) / len(ps)
    var = sum((x - rerata) ** 2 for x in ps) / (len(ps) - 1)
    assert abs(rerata - d["psnr"]["mean"]) < 1e-9, "rerata di JSON tidak cocok"
    assert abs(var ** 0.5 - d["psnr"]["std"]) < 1e-9, "std di JSON tidak cocok (ddof=1?)"


@skip_tanpa_artefak
def test_tulisan_di_dokumen_memakai_angka_artefak():
    """Angka rerata dan std di dokumen harus berasal dari JSON, bukan ditulis manual."""
    d = json.loads(_baca(MS))
    teks = _baca(DOK).replace(".", ",")
    for kunci, fmt in (("psnr", "{:.3f}"), ("delta_psnr_vs_bicubic", "{:.3f}")):
        rerata = fmt.format(d[kunci]["mean"]).replace(".", ",")
        std = fmt.format(d[kunci]["std"]).replace(".", ",")
        assert rerata in teks, f"rerata {kunci} ({rerata}) tidak ada di dokumen"
        assert std in teks, f"std {kunci} ({std}) tidak ada di dokumen"


@skip_tanpa_artefak
@pytest.mark.skipif(not os.path.exists(NASKAH), reason="naskah tidak ada")
def test_naskah_memuat_hasil_multi_seed():
    d = json.loads(_baca(MS))
    t = _baca(NASKAH)
    rerata = "{:.3f}".format(d["psnr"]["mean"]).replace(".", ",")
    assert "### 4.9.7" in t, "subbab 4.9.7 (ketahanan seed) tidak ada di naskah"
    assert rerata in t, f"rerata PSNR multi-seed ({rerata}) tidak ada di naskah"
    # klaim lama 'seluruh angka berasal dari seed 42' harus sudah tidak ada
    assert "Seluruh angka berasal dari seed 42" not in t
