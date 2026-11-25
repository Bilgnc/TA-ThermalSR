"""Penjaga integritas sitasi naskah: setiap [n] yang disitasi harus terdaftar,
dan setiap entri Daftar Pustaka harus benar-benar disitasi.

Kenapa tes ini ada: §2.3.5–2.3.7 menyebut RCAN, SwinIR, dan SRGAN tanpa nomor
sitasi padahal ketiganya sudah ada di draf Bab II sebagai [24]–[26]. Kesalahan
semacam itu tidak terlihat saat membaca dan tidak tertangkap tes gambar — hanya
tertangkap bila nomor sitasi dihitung.

Tes ini membaca naskah dari vault, jadi otomatis skip pada salinan bersih yang
tidak menyertakan vault (vault di-`.gitignore`).
"""
from __future__ import annotations

import os
import re
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))

NASKAH = os.path.join(PROJECT_ROOT, "Obsidian", "10_Paper",
                      "Laporan TA - LENGKAP (Dataset EE).md")

skip_tanpa_naskah = pytest.mark.skipif(
    not os.path.exists(NASKAH), reason="naskah tidak ada (vault di-.gitignore)")


def _baca() -> str:
    with open(NASKAH, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


def _bagian(t: str, awal: str, akhir: str) -> str:
    i = t.find(awal)
    assert i >= 0, f"penanda '{awal}' tidak ditemukan"
    j = t.find(akhir, i)
    assert j > i, f"penanda '{akhir}' tidak ditemukan setelah '{awal}'"
    return t[i:j]


def _daftar_pustaka(t: str) -> str:
    return _bagian(t, "# DAFTAR PUSTAKA", "# LAMPIRAN")


def _badan(t: str) -> str:
    """Naskah tanpa Daftar Pustaka — agar entri daftar tidak dihitung sebagai sitasi."""
    i = t.find("# DAFTAR PUSTAKA")
    return t[:i] if i > 0 else t


def _bab(t: str) -> str:
    """Badan bab mulai BAB II sampai sebelum Daftar Pustaka.

    Mengapa bukan dari Bab I: abstrak dan rumusan masalah menyebut nama model
    sebagai **objek pembanding** ("model pembanding ESPCN, VDSR, serta EDSR"),
    yang memang tidak perlu nomor sitasi di tempat. Kewajiban sitasi berlaku di
    Bab II, tempat tiap arsitektur dibahas dan diperkenalkan.
    """
    i = t.find("# BAB II")
    assert i >= 0, "penanda '# BAB II' tidak ditemukan"
    j = t.find("# DAFTAR PUSTAKA")
    assert j > i, "Daftar Pustaka tidak ditemukan setelah Bab II"
    return t[i:j]


@skip_tanpa_naskah
def test_setiap_sitasi_ada_di_daftar_pustaka():
    t = _baca()
    terdaftar = {int(n) for n in re.findall(r"^\[(\d+)\]", _daftar_pustaka(t), re.M)}
    disitasi = {int(n) for n in re.findall(r"\[(\d+)\]", _badan(t))}

    assert terdaftar, "Daftar Pustaka kosong"
    hilang = sorted(disitasi - terdaftar)
    assert not hilang, f"disitasi tapi tidak ada di Daftar Pustaka: {hilang}"


@skip_tanpa_naskah
def test_setiap_entri_daftar_pustaka_disitasi():
    """Entri menganggur menandakan naskah kehilangan bagian, atau daftar menumpuk."""
    t = _baca()
    terdaftar = {int(n) for n in re.findall(r"^\[(\d+)\]", _daftar_pustaka(t), re.M)}
    disitasi = {int(n) for n in re.findall(r"\[(\d+)\]", _badan(t))}

    menganggur = sorted(terdaftar - disitasi)
    assert not menganggur, f"terdaftar tapi tak pernah disitasi: {menganggur}"


@skip_tanpa_naskah
def test_nomor_daftar_pustaka_berurutan_tanpa_lompat():
    t = _baca()
    nomor = [int(n) for n in re.findall(r"^\[(\d+)\]", _daftar_pustaka(t), re.M)]
    assert nomor == list(range(1, len(nomor) + 1)), f"nomor tidak berurutan: {nomor}"


@skip_tanpa_naskah
def test_model_yang_dibahas_memiliki_nomor_sitasi():
    """Sebutan PERTAMA setiap arsitektur harus disertai nomor sitasinya.

    Memeriksa seluruh dokumen tidak cukup: saat bug lama disimulasikan (nomor
    sitasi dihapus dari §2.2.3), tes tetap lolos karena `RCAN [24]` muncul lagi
    di §5.3. Yang benar adalah memeriksa **sebutan pertama** — di situlah pembaca
    pertama kali bertemu nama itu dan membutuhkan rujukannya.

    Jendela 250 karakter dipakai agar judul subbab yang menyebut nama model
    ("### 2.3.6 Transformer: SwinIR") tetap lolos bila sitasinya ada di kalimat
    pertama paragraf berikutnya.
    """
    t = _bab(_baca())
    wajib = {
        "SRCNN": "[1]",
        "VDSR": "[2]",
        "EDSR": "[3]",
        "ESPCN": "[4]",
        "RCAN": "[24]",
        "SwinIR": "[25]",
        "SRGAN": "[26]",
    }
    kurang = []
    for nama, nomor in wajib.items():
        idx = t.find(nama)
        if idx < 0:
            kurang.append(f"{nama} tidak dibahas sama sekali")
            continue
        jendela = t[idx:idx + 250]
        if nomor not in jendela:
            baris = t[:idx].count("\n") + 1
            kurang.append(f"{nama} (baris {baris}) tanpa {nomor}")
    assert not kurang, "model disebut tanpa nomor sitasi: " + "; ".join(kurang)


@skip_tanpa_naskah
def test_setiap_doi_berformat_benar():
    """DOI harus utuh di dalam backtick — bukan terpotong atau bercampur tanda baca."""
    t = _baca()
    blok = _daftar_pustaka(t)
    doi = re.findall(r"`(10\.[^`]+)`", blok)
    assert len(doi) >= 20, f"DOI yang terbaca hanya {len(doi)}"
    cacat = [d for d in doi if not re.fullmatch(r"10\.\d{4,9}/\S+", d)]
    assert not cacat, f"DOI tidak sesuai pola: {cacat}"
    # tidak boleh ada DOI di luar backtick (salah format, tidak terbaca)
    sisa = re.sub(r"`[^`]*`", "", blok)
    liar = re.findall(r"10\.\d{4,9}/\S+", sisa)
    assert not liar, f"DOI di luar backtick: {liar}"


@skip_tanpa_naskah
def test_rujukan_silang_bagian_bertujuan_ada():
    """`§x.y` harus menunjuk subbab yang benar-benar ada di naskah."""
    t = _baca()
    judul = set(re.findall(r"^#{2,3} (\d+(?:\.\d+)+)", t, re.M))
    dirujuk = set(re.findall(r"§(\d+(?:\.\d+)+)", t))
    hilang = sorted(dirujuk - judul)
    assert not hilang, f"rujukan silang tanpa tujuan: {hilang}"


@skip_tanpa_naskah
def test_entri_daftar_pustaka_dipisah_baris_kosong():
    """Entri [n] harus dipisah baris kosong.

    Markdown menggabungkan baris berurutan menjadi satu paragraf, sehingga dua
    entri tanpa baris kosong akan menyatu saat diekspor ke DOCX — [25] dan [26]
    sempat tertelan ke dalam paragraf [24] dan hilang dari daftar cetak. Tes ini
    menjaga penyebabnya, bukan gejalanya di DOCX.
    """
    t = _baca()
    blok = _daftar_pustaka(t)
    baris = blok.split("\n")
    nomor = [(i, int(m.group(1))) for i, b in enumerate(baris)
             if (m := re.match(r"^\[(\d+)\]", b))]
    assert len(nomor) >= 20, f"entri terbaca hanya {len(nomor)}"

    menempel = []
    for (i1, n1), (i2, n2) in zip(nomor, nomor[1:]):
        # baris antara kedua entri harus memuat setidaknya satu baris kosong
        antara = baris[i1 + 1:i2]
        if not any(b.strip() == "" for b in antara):
            menempel.append(f"[{n1}]–[{n2}]")
    assert not menempel, f"entri tanpa baris kosong (akan menyatu di DOCX): {menempel}"


@skip_tanpa_naskah
def test_keputusan_dec_yang_dirujuk_ada_di_decision_log():
    """Naskah mengutip `DEC-nnn`; nomor itu harus ada di `docs/decision_log.md`.

    Pernah terjadi: naskah merujuk DEC-021 untuk pengecualian ERA5, padahal
    DEC-021 adalah keputusan tentang jadwal pengambilan data. Nomor yang salah
    tidak terlihat saat membaca karena formatnya benar.
    """
    t = _baca()
    log_path = os.path.join(PROJECT_ROOT, "docs", "decision_log.md")
    if not os.path.exists(log_path):
        pytest.skip("docs/decision_log.md tidak ada")
    with open(log_path, encoding="utf-8") as f:
        log = f.read()
    terdaftar = set(re.findall(r"^## (DEC-\d+)", log, re.M))
    dirujuk = set(re.findall(r"\bDEC-\d+", t))

    assert dirujuk, "naskah tidak merujuk keputusan apa pun"
    hilang = sorted(dirujuk - terdaftar)
    assert not hilang, f"naskah merujuk keputusan yang tidak ada di log: {hilang}"
