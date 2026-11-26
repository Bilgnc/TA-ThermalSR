"""Penjaga indeks `docs/decision_log.md`.

Audit C5: 28 keputusan tanpa daftar isi membuat pembimbing mencari manual. Indeks
di kepala dokumen dibangun dari isi, dan tes ini memastikan tidak ada keputusan yang
terlewat — termasuk keputusan yang ditambahkan di masa depan.
"""
from __future__ import annotations

import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "docs", "decision_log.md")

skip = pytest.mark.skipif(not os.path.exists(LOG), reason="decision_log.md tidak ada")


def _baca() -> str:
    with open(LOG, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


@skip
def test_setiap_keputusan_ada_di_indeks():
    t = _baca()
    # indeks = blok tabel antara "## Indeks" dan "## DEC-001"
    i = t.find("## Indeks")
    j = t.find("## DEC-")
    assert i >= 0 and j > i, "struktur indeks tidak ditemukan"
    indeks = t[i:j]
    terdaftar = set(re.findall(r"\| (DEC-\d+) \|", indeks))

    keputusan = re.findall(r"^## (DEC-\d+) - ", t, re.M)
    assert keputusan, "tidak ada heading DEC-"
    hilang = [k for k in keputusan if k not in terdaftar]
    assert not hilang, f"keputusan belum masuk indeks: {hilang}"


@skip
def test_indeks_tidak_memuat_keputusan_hantu():
    """Entri indeks yang tidak punya bagian badan = salah ketik atau sisa penghapusan."""
    t = _baca()
    i, j = t.find("## Indeks"), t.find("## DEC-")
    terdaftar = set(re.findall(r"\| (DEC-\d+) \|", t[i:j]))
    keputusan = set(re.findall(r"^## (DEC-\d+) - ", t, re.M))
    hantu = sorted(terdaftar - keputusan)
    assert not hantu, f"indeks menyebut keputusan yang tidak ada: {hantu}"


@skip
def test_kode_keputusan_berurutan_tanpa_lompat():
    t = _baca()
    nomor = [int(k.split("-")[1]) for k in re.findall(r"^## (DEC-\d+) - ", t, re.M)]
    assert nomor == sorted(nomor), "urutan DEC tidak menaik"
    lompat = [b for a, b in zip(nomor, nomor[1:]) if b != a + 1]
    assert not lompat, f"nomor DEC melompat: setelah {lompat and '?'} → {lompat}"


@skip
def test_setiap_keputusan_punya_alasan():
    """Keputusan tanpa alasan tidak dapat dipertahankan saat sidang.

    Dua gaya penulisan dipakai di dokumen ini: entri lama berbahasa Inggris memakai
    `Reason:`, entri panjang berbahasa Indonesia memakai `**Alasan:**` atau
    `**Konteks:**` (yang menjelaskan mengapa keputusan diambil). Keduanya diterima;
    yang ditolak adalah entri tanpa jejak alasan sama sekali.
    """
    t = _baca()
    blok = re.split(r"^## DEC-\d+ - ", t, flags=re.M)[1:]
    tanpa = [b.splitlines()[0].strip() for b in blok
             if not re.search(r"^(Reason:|\*\*Alasan:\*\*|\*\*Konteks:\*\*)", b, re.M)]
    assert not tanpa, f"keputusan tanpa alasan: {tanpa}"
