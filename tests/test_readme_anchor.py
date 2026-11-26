"""Penjaga tautan internal README.

Latar: README pernah memuat tautan `#keterbatasan-dataset--baca-sebelum-menafsirkan-angka`
yang menunjuk heading **di dalam blockquote** — tidak dapat dipastikan mendapat anchor,
sehingga tautannya mati. Tautan mati di halaman pertama repo membuat dokumen tampak
tidak dirawat, dan pembaca tidak sampai ke bagian yang dituju.

Tes ini menerapkan algoritma slug GitHub pada setiap heading, lalu memastikan setiap
tautan `](#...)` punya tujuan.
"""
from __future__ import annotations

import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")

skip = pytest.mark.skipif(not os.path.exists(README), reason="README.md tidak ada")


def slug_github(judul: str) -> str:
    """Slug anchor menurut GitHub: lowercase, buang tanda baca, spasi → satu hyphen."""
    s = judul.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    return s.replace(" ", "-")


def _baca() -> str:
    with open(README, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


@skip
def test_semua_tautan_internal_bertujuan():
    t = _baca()
    # Heading harus di awal baris (bukan di dalam blockquote): heading di dalam
    # blockquote tidak dijamin mendapat id oleh GitHub, jadi tidak dihitung tersedia.
    tersedia = {slug_github(j) for j in re.findall(r"^#{1,6} (.+)$", t, re.M)}
    dirujuk = set(re.findall(r"\]\(#([^)]+)\)", t))

    if not dirujuk:
        pytest.skip("README ini tidak memakai tautan internal — tidak ada yang diperiksa")

    hilang = sorted(dirujuk - tersedia)
    assert not hilang, (
        "tautan internal tanpa tujuan: " + ", ".join("#" + h for h in hilang)
    )


@skip
def test_readme_memuat_keterbatasan_dataset():
    """Keterbatasan wajib muncul di paruh atas README, bukan hanya di bagian akhir.

    Pengguna melaporkan catatan kekurangan tidak terlihat di halaman repo GitHub.
    Isinya ada, tetapi baru muncul setelah baris ke-100 sehingga tidak terbaca tanpa
    scroll. Tes ini memastikan peringatan itu tetap berada dekat judul.
    """
    t = _baca()
    baris = t.split("\n")
    n = len(baris)
    posisi = [i + 1 for i, b in enumerate(baris)
              if "Keterbatasan dataset" in b or "bukan mosaik" in b.lower()]
    assert posisi, "README tidak menyebut keterbatasan dataset sama sekali"
    assert min(posisi) <= max(40, int(n * 0.15)), (
        f"keterbatasan baru muncul di baris {min(posisi)} dari {n} — terlalu jauh dari judul"
    )


@skip
def test_readme_menyebut_tiga_keterbatasan_utama():
    """Tiga hal yang paling sering disalahpahami harus tertulis eksplisit."""
    t = _baca().lower()
    wajib = {
        "peta mosaik / seluruh Pulau Jawa": "pulau jawa",
        "band QA_PIXEL tidak ada": "qa_pixel",
        "cakupan tidak merata": "10–13",
    }
    kurang = [nama for nama, kata in wajib.items() if kata not in t]
    assert not kurang, f"README tidak menyebut: {kurang}"


@skip
def test_readme_tidak_menjanjikan_peta_seluruh_jawa():
    """Kalimat yang menyiratkan mosaik Jawa penuh adalah klaim yang tidak dapat dipenuhi."""
    t = _baca().lower()
    terlarang = [
        r"peta suhu (seluruh|se-jawa)",
        r"mosaik (penuh|seluruh) pulau jawa(?! tidak)",
        r"resolusi 30 ?m untuk seluruh jawa",
    ]
    for pola in terlarang:
        for m in re.finditer(pola, t):
            konteks = t[max(0, m.start() - 90):m.end() + 90]
            assert "tidak" in konteks or "bukan" in konteks, (
                f"klaim berlebihan tanpa penyangkalan: ...{konteks.strip()}..."
            )
