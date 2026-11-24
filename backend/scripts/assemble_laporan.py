"""Susun satu dokumen laporan dari Bab I, II, dan III.

Sumber tunggal tetap berkas per bab (agar tidak ada dua versi teks). Skrip ini
menggabungkan badan tiap bab, membuang bagian internal (status prodi, "Kaitan"),
lalu menyatukan daftar pustaka dan menambahkan daftar isi otomatis.

Keluaran: Obsidian/10_Paper/Laporan TA - Bab I-III.md
"""
from __future__ import annotations

import re
from pathlib import Path

VAULT = Path(r"G:\TA\Anthel\Obsidian\10_Paper")
FILES = {
    "I": VAULT / "Laporan TA - Bab I Pendahuluan.md",
    "II": VAULT / "Laporan TA - Bab II Landasan Teori.md",
    "III": VAULT / "Laporan TA - Bab III Metodologi.md",
    "IV": VAULT / "Laporan TA - Bab IV Hasil dan Pembahasan.md",
    "V": VAULT / "Laporan TA - Bab V Kesimpulan.md",
}
OUT = VAULT / "Laporan TA - Bab I-V.md"


def baca(p: Path) -> str:
    t = p.read_text(encoding="utf-8")
    t = t.replace("\r\n", "\n")
    # buang frontmatter YAML
    if t.startswith("---"):
        t = t.split("---", 2)[2].lstrip("\n")
    return t


def potong(teks: str, mulai: str, akhir: str | None) -> str:
    i = teks.index(mulai)
    j = teks.index(akhir) if akhir else len(teks)
    return teks[i:j].strip("\n")


def kumpulan_pustaka(teks: str) -> list[str]:
    """Ambil baris '[n] ...' dari bagian Daftar Pustaka sebuah bab."""
    m = re.search(r"^\[1\]|^\[24\]", teks, flags=re.M)
    if not m:
        return []
    blok = teks[m.start():]
    baris = []
    for ln in blok.splitlines():
        s = ln.strip()
        # Berhenti di akhir daftar pustaka: tanpa ini, tabel/checklist yang
        # kebetulan berada setelahnya menempel ke entri terakhir ([23], [32]).
        if s.startswith(("## ", "# ", "---", "|", "- ", "**Calon", "**Butir")):
            break
        if re.match(r"^\[\d+\]\s", ln):
            baris.append(s)
        elif baris and s and not s.startswith(("[", ">", "**Rujukan")):
            # lanjutan baris (jarang) — tempel
            baris[-1] += " " + s
    return baris


def rapikan_daftar(teks: str) -> str:
    """Bangun ulang Daftar Tabel & Daftar Gambar dari caption di batang tubuh.

    Daftar lama ditulis manual sehingga nomor/judulnya tertinggal saat bab
    diregenerasi (mis. Tabel 4.1–4.7 tidak pernah masuk daftar).
    """
    for jenis, mulai, akhir in (("Tabel", "## g. Daftar Tabel", "## h. Daftar Gambar"),
                                ("Gambar", "## h. Daftar Gambar", "## i.")):
        i = teks.find(mulai)
        j = teks.find(akhir, i + 1) if i >= 0 else -1
        if i < 0 or j < 0:
            continue
        blok = teks[i:j]
        header = f"| Nomor | Nama {jenis} | Halaman |\n|---|---|---|\n"
        if header not in blok:
            continue
        dilihat, baris = set(), []
        pola = (rf"!\[{jenis} (\d+\.\d+)([^\]]*)\]" if jenis == "Gambar"
                else rf"\*\*{jenis} (\d+\.\d+)\*\* ([^\n]+)")
        for nomor, judul in re.findall(pola, teks):
            if nomor in dilihat:
                continue
            dilihat.add(nomor)
            judul = re.sub(r"\s+", " ", judul).strip(" .")
            baris.append(f"| {jenis} {nomor} | {judul} | … |")
        baris.sort(key=lambda s: tuple(int(x) for x in
                                       s.split("|")[1].split()[-1].split(".")))
        kepala = blok.split(header)[0] + header
        teks = teks[:i] + kepala + "\n".join(baris) + "\n\n" + teks[j:]
    return teks


def daftar_isi(teks: str) -> str:
    baris = ["## Daftar Isi", ""]
    for ln in teks.splitlines():
        if ln.startswith("## ") and not ln.startswith("## Daftar Isi"):
            baris.append(f"- **{ln[3:].strip()}**")
        elif ln.startswith("### "):
            baris.append(f"  - {ln[4:].strip()}")
    return "\n".join(baris)


def rapikan_gambar(teks: str) -> str:
    """Caption ganda: bold '**Gambar X** ...' + alt gambar membuat keterangan tercetak
    dua kali. Gabungkan menjadi satu caption (alt) dan hapus baris bold-nya."""
    pola = re.compile(r"^\*\*(Gambar [0-9.]+\*\*[^\n]*)\n\n!\[([^\]]*)\]", re.M)
    teks = pola.sub(lambda m: "![" + m.group(1).replace("**", "") + "]", teks)
    # sisa gambar tanpa bold caption: biarkan alt sebagai caption
    return teks


def ratakan_daftar(teks: str) -> str:
    """Ubah daftar bernomor menjadi paragraf bernomor eksplisit.

    Word meneruskan penomoran antar-daftar (1.3 lanjut ke 1.4), sehingga daftar
    tujuan bisa mulai dari 27. Nomor eksplisit selalu benar.
    """
    keluaran, i, baris = [], 0, teks.split("\n")
    while i < len(baris):
        m = re.match(r"^(\s*)(\d+)\.\s+(.*)$", baris[i])
        if not m:
            keluaran.append(baris[i]); i += 1; continue
        n = int(m.group(2))
        isi = [m.group(3)]
        i += 1
        while i < len(baris) and baris[i].startswith("   ") and baris[i].strip():
            isi.append(baris[i].strip()); i += 1
        keluaran.append(f"**{n}.** " + " ".join(isi))
        keluaran.append("")
    return "\n".join(keluaran)


def main() -> None:
    i = baca(FILES["I"])
    ii = baca(FILES["II"])
    iii = baca(FILES["III"])
    iv = baca(FILES["IV"]) if FILES["IV"].exists() else ""
    v = baca(FILES["V"]) if FILES["V"].exists() else ""

    depan = potong(i, "# Bagian Awal (front matter)", "# BAB I — PENDAHULUAN")
    depan = depan.replace("# Bagian Awal (front matter)", "# BAGIAN AWAL").strip()

    bab1 = potong(i, "# BAB I — PENDAHULUAN", "# Daftar Pustaka (Bagian Bab I)")
    bab2 = potong(ii, "# BAB II LANDASAN TEORI", "## Daftar Pustaka (Bagian Bab II)")
    bab3 = potong(iii, "# BAB III METODOLOGI PENELITIAN", "## Kaitan")
    bab4 = potong(iv, "# BAB IV HASIL DAN PEMBAHASAN", "## Kaitan") if iv else ""
    bab5 = potong(v, "# BAB V PENUTUP", "## Kaitan") if v else ""

    pustaka = kumpulan_pustaka(i) + kumpulan_pustaka(ii)
    seen, unik = set(), []
    for p in pustaka:
        nomor = re.match(r"^\[(\d+)\]", p)
        if nomor and nomor.group(1) not in seen:
            seen.add(nomor.group(1))
            unik.append(p)
    unik.sort(key=lambda s: int(re.match(r"^\[(\d+)\]", s).group(1)))

    isi = "\n\n".join([depan, bab1, bab2, bab3]
                       + ([bab4] if bab4 else []) + ([bab5] if bab5 else []))
    toc = daftar_isi(isi)

    isi = rapikan_gambar(isi)
    isi = ratakan_daftar(isi)
    kepala = (
        "---\n"
        'title: "Laporan Tugas Akhir — Bab I sampai Bab V\n'
        "type: report\n"
        "tags: [paper, laporan, gabungan]\n"
        "status: \"dokumen gabungan (dibuat otomatis)\"\n"
        "---\n\n"
        "# LAPORAN TUGAS AKHIR\n\n"
        "**SUPER-RESOLUTION CITRA TERMAL LANDSAT 9 BAND ST_B10 UNTUK PENINGKATAN "
        "DETAIL SUHU PERMUKAAN PULAU JAWA MENGGUNAKAN RESIDUAL CONVOLUTIONAL NEURAL NETWORK**\n\n"
        "> Dokumen ini digabung otomatis oleh `backend/scripts/assemble_laporan.py` dari\n"
        "> berkas Bab I, II, dan III. Jangan mengedit berkas ini langsung — edit bab\n"
        "> sumbernya, lalu jalankan ulang skrip.\n\n"
        "---\n\n"
    )

    ekor = (
        "\n\n---\n\n# DAFTAR PUSTAKA\n\n"
        + "\n".join(unik)
        + "\n\n**Rujukan teknis:**\n\n"
        "- USGS. *Landsat 9 Collection 2 Level-2 Science Product Guide* — dasar konversi "
        "DN → Kelvin dan tabel bit `QA_PIXEL`.\n"
        "\n---\n\n# LAMPIRAN\n\n"
        "| Lampiran | Isi | Berkas |\n|---|---|---|\n"
        "| A | Konfigurasi eksperimen | `configs/exp_001.yaml` |\n"
        "| B | Skrip praproses & pelatihan | `backend/scripts/` |\n"
        "| C | Metrik resmi + sidecar provenance | `results/metrics/` |\n"
        "| D | Gambar & peta | `results/figures/` |\n"
        "| E | Purwarupa GUI resmi | `frontend/app_hasil_ee.py`, `start.bat` / `start_hasil.bat` |\n"
        "| E2 | GUI lama (LEGACY, dataset Landsat 9) | `frontend/app.py` |\n"
    )

    gabung = rapikan_daftar(kepala + toc + "\n\n---\n\n" + isi + ekor)
    OUT.write_text(gabung, encoding="utf-8")
    print(f"tersimpan: {OUT}")
    print(f"  kata: {len((kepala + isi).split()):,} | pustaka: {len(unik)}")


if __name__ == "__main__":
    main()