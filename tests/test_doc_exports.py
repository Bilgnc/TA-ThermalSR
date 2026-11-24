"""Uji konverter markdown → DOCX/PDF (draf TA).

Memakai mesin PDF `reportlab` (murni Python) supaya uji tidak bergantung pada
Microsoft Word yang lambat dan tidak tersedia di server Linux.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "backend", "scripts", "md_to_docx.py")
PY = sys.executable

MD = """---
tags: [uji]
---

# Judul Uji Konversi

Paragraf dengan **tebal**, *miring*, `kode`, dan tautan [sumber](https://contoh.id).

## Sub-bagian

- butir satu
- butir dua

1. langkah satu
2. langkah dua

| Metode | PSNR | SSIM |
|---|---|---|
| Ours | 57,04 | 0,9893 |
| Bicubic | 51,74 | 0,9771 |

> Catatan penting yang dikutip.

```python
x = 1 + 1
```

✅ selesai · 📚 referensi
"""


def _run(md_path: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, SCRIPT, md_path, *extra], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def _write(tmp_path) -> str:
    p = os.path.join(str(tmp_path), "uji.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write(MD)
    return p


def test_docx_dibuat_dan_terbaca(tmp_path):
    md = _write(tmp_path)
    out = os.path.join(str(tmp_path), "out.docx")
    res = _run(md, "--out", out)
    assert res.returncode == 0, res.stdout + res.stderr
    assert os.path.getsize(out) > 5000

    from docx import Document
    doc = Document(out)
    teks = "\n".join(p.text for p in doc.paragraphs)
    for wajib in ("Judul Uji Konversi", "butir satu", "Catatan penting", "x = 1 + 1"):
        assert wajib in teks, wajib
    # judul tidak boleh dobel (auto-header + H1 catatan)
    assert teks.count("Judul Uji Konversi") == 1
    # frontmatter YAML harus dibuang
    assert "tags: [uji]" not in teks
    # tabel benar-benar jadi tabel
    assert len(doc.tables) == 1
    cells = [c.text for row in doc.tables[0].rows for c in row.cells]
    assert "PSNR" in cells and "57,04" in cells
    # emoji dinetralkan (font emoji raksasa tidak ikut ditanam)
    assert "[OK]" in teks and "[referensi]" in teks


def test_pdf_reportlab_kecil_dan_berisi(tmp_path):
    md = _write(tmp_path)
    out = os.path.join(str(tmp_path), "out.docx")
    res = _run(md, "--out", out, "--pdf", "--pdf-engine", "reportlab")
    assert res.returncode == 0, res.stdout + res.stderr
    pdf = os.path.join(str(tmp_path), "out.pdf")
    assert os.path.exists(pdf)
    # PDF teks sederhana harus kecil (< 200 KB); Word+emoji bisa ~4 MB
    assert os.path.getsize(pdf) < 200_000

    from pypdf import PdfReader
    reader = PdfReader(pdf)
    assert len(reader.pages) >= 1
    isi = "\n".join(p.extract_text() for p in reader.pages)
    for wajib in ("Judul Uji Konversi", "Catatan penting", "57,04"):
        assert wajib in isi, wajib


def test_parsed_block_lengkap(tmp_path):
    md = _write(tmp_path)
    sys.path.insert(0, os.path.join(ROOT, "backend", "scripts"))
    import importlib
    mod = importlib.import_module("md_to_docx")
    blocks = mod.parse_md(open(md, encoding="utf-8").read())
    jenis = [b["type"] for b in blocks]
    for wajib in ("heading", "para", "list", "table", "quote", "code"):
        assert wajib in jenis, (wajib, jenis)
    tabel = next(b for b in blocks if b["type"] == "table")
    assert tabel["rows"][0][:2] == ["Metode", "PSNR"]
    # penanda inline dipertahankan di blok (format diterapkan saat menulis)
    para = next(b for b in blocks if b["type"] == "para")
    assert "**tebal**" in para["text"] and "`kode`" in para["text"]