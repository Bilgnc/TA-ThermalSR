"""Konversi catatan Markdown (vault Obsidian / draf paper) ke .docx dan .pdf.

Dirancang untuk draf TA: heading, tabel, daftar, blok kode, blockquote, gambar
lokal, dan teks tebal/miring diterjemahkan ke gaya Word. PDF dihasilkan lewat
Microsoft Word (COM, kualitas cetak) dengan cadangan murni-Python (reportlab)
bila Word tidak tersedia/gagal.

Usage:
    python backend/scripts/md_to_docx.py "Obsidian/06_Experiments/Report_TA_Skripsi.md"
    python backend/scripts/md_to_docx.py draf.md --pdf --out results/dokumen/Draf.docx
    python backend/scripts/md_to_docx.py draf.md --pdf --pdf-engine reportlab
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime

# --------------------------------------------------------------------------- #
#  Parser Markdown sederhana (cukup untuk catatan/draf TA)
# --------------------------------------------------------------------------- #
FM_RE = re.compile(r"^---\s*$")


def parse_md(text: str) -> list[dict]:
    """Ubah markdown menjadi daftar blok: heading/para/table/list/code/quote/img."""
    lines = text.split("\n")
    # buang frontmatter YAML
    if lines and FM_RE.match(lines[0]):
        for i in range(1, len(lines)):
            if FM_RE.match(lines[i]):
                lines = lines[i + 1:]
                break
    blocks: list[dict] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i].rstrip()
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            lang = s[3:].strip()
            body = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            i += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(body)})
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            blocks.append({"type": "heading", "level": len(m.group(1)),
                           "text": m.group(2).strip()})
            i += 1
            continue
        if re.match(r"^(-{3,}|\*{3,}|_{3,})$", s):
            blocks.append({"type": "rule"})
            i += 1
            continue
        if s.startswith(">"):
            quote = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            blocks.append({"type": "quote", "text": " ".join(q for q in quote if q)})
            continue
        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= {"-", ":", " "} for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                blocks.append({"type": "table", "rows": rows})
            continue
        if re.match(r"^([-*+]|\d+\.)\s+", s):
            items = []
            ordered = bool(re.match(r"^\d+\.\s+", s))
            while i < n and re.match(r"^([-*+]|\d+\.)\s+", lines[i].strip()):
                items.append(re.sub(r"^([-*+]|\d+\.)\s+", "", lines[i].strip()))
                i += 1
            blocks.append({"type": "list", "ordered": ordered, "items": items})
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", s)
        if m:
            blocks.append({"type": "image", "alt": m.group(1), "path": m.group(2)})
            i += 1
            continue
        # paragraf (gabungkan baris berurutan)
        para = [s]
        i += 1
        while i < n and lines[i].strip() and not re.match(
                r"^(#{1,6}\s|\||>|```|!\[|([-*+]|\d+\.)\s|(-{3,}))", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        blocks.append({"type": "para", "text": " ".join(para)})
    return blocks


# Emoji memaksa Word menanam SELURUH font Segoe UI Emoji (~4 MB untuk 4 halaman
# teks). Diganti tag teks pendek; simbol yang ada di Calibri (✓ ✗ ⚠ → ·) tetap.
EMOJI_MAP = {
    "✅": "[OK]", "⬜": "[ ]", "🟡": "[~]", "❌": "[x]", "⚠️": "[!]", "⚠": "[!]",
    "📚": "[referensi]", "📄": "[dokumen]", "📁": "[folder]", "📝": "[catatan]",
    "📊": "[grafik]", "📈": "[grafik]", "🗺️": "[peta]", "🗺": "[peta]",
    "🧪": "[eksperimen]", "🔧": "[perbaikan]", "🐞": "[bug]", "🧩": "[bagian]",
    "🎯": "[target]", "💡": "[catatan]", "🧭": "[arah]", "🗂": "[arsip]",
    "🏁": "[selesai]", "🚧": "[!]", "⛔": "[stop]", "🔄": "[ulang]", "🕒": "[waktu]",
    "🌡": "[suhu]", "🛰": "[satelit]", "🖼": "[gambar]", "🧱": "[blok]",
    "🤝": "[kesepakatan]", "🔍": "[cek]", "📌": "[catatan]", "🔗": "[tautan]",
}
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U0000FE0F\U00002B00-\U00002BFF]{1,}")


def neuter_emoji(text: str) -> str:
    """Ganti emoji dengan tag teks supaya font emoji raksasa tidak ditanam."""
    for k, v in EMOJI_MAP.items():
        text = text.replace(k, v)
    return _EMOJI_RE.sub("", text)


INLINE_RE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`|\[[^\]]+?\]\([^)]+?\))")


def strip_inline(text: str) -> str:
    """Bersihkan penanda inline untuk jalur teks polos (PDF reportlab)."""
    text = re.sub(r"\[([^\]]+?)\]\(([^)]+?)\)", r"\1 (\2)", text)
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\1", text)
    return text


def add_runs(paragraph, text: str) -> None:
    """Tulis teks dengan format **tebal**, *miring*, `kode`, dan tautan."""
    for token in INLINE_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            paragraph.add_run(token[2:-2]).bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            paragraph.add_run(token[1:-1]).italic = True
        elif token.startswith("[") and "](" in token:
            m = re.match(r"\[(.*?)\]\((.*?)\)", token)
            if m:
                paragraph.add_run(f"{m.group(1)} ({m.group(2)})")
        else:
            paragraph.add_run(token)


# --------------------------------------------------------------------------- #
#  DOCX
# --------------------------------------------------------------------------- #
def build_docx(blocks, title: str, out_path: str, root: str):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Cm(2.2)
        s.left_margin = s.right_margin = Cm(2.4)

    h = doc.add_paragraph()
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = h.add_run(title)
    run.bold = True
    run.font.size = Pt(16)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run(f"Dibuat otomatis dari Markdown · {datetime.now():%Y-%m-%d %H:%M}")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    doc.add_paragraph()

    for b in blocks:
        t = b["type"]
        if t == "heading":
            lvl = min(b["level"], 4)
            doc.add_heading(strip_inline(b["text"]), level=lvl)
        elif t == "para":
            add_runs(doc.add_paragraph(), b["text"])
        elif t == "quote":
            p = doc.add_paragraph()
            add_runs(p, b["text"])
            p.paragraph_format.left_indent = Cm(0.8)
            for run in p.runs:
                run.italic = True
                run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        elif t == "list":
            for it in b["items"]:
                add_runs(doc.add_paragraph(style="List Number" if b["ordered"]
                                           else "List Bullet"), it)
        elif t == "code":
            p = doc.add_paragraph()
            run = p.add_run(b["text"])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            p.paragraph_format.left_indent = Cm(0.5)
        elif t == "table":
            rows = b["rows"]
            tbl = doc.add_table(rows=0, cols=max(len(r) for r in rows))
            tbl.style = "Light Grid Accent 1"
            for ri, row in enumerate(rows):
                cells = tbl.add_row().cells
                for ci, val in enumerate(row):
                    if ci >= len(cells):
                        continue
                    cells[ci].text = ""
                    add_runs(cells[ci].paragraphs[0], val)
                    for run in cells[ci].paragraphs[0].runs:
                        run.font.size = Pt(9)
                        if ri == 0:
                            run.bold = True
            doc.add_paragraph()
        elif t == "image":
            p = os.path.join(root, b["path"]) if not os.path.isabs(b["path"]) else b["path"]
            if os.path.exists(p):
                doc.add_picture(p, width=Cm(15.5))
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cr = cap.add_run(b["alt"] or os.path.basename(p))
                cr.italic = True
                cr.font.size = Pt(9)
            else:
                doc.add_paragraph(f"[gambar tidak ditemukan: {b['path']}]")
        elif t == "rule":
            pass

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    doc.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
#  PDF
# --------------------------------------------------------------------------- #
def docx_to_pdf_word(docx_path: str, pdf_path: str) -> bool:
    """DOCX → PDF memakai Microsoft Word (COM). Kembalikan True bila berhasil."""
    try:
        import win32com.client  # noqa: F401
    except Exception as exc:
        print(f"[pdf] pywin32 tidak siap: {exc}")
        return False
    try:
        import pythoncom
        import win32com.client as win32

        pythoncom.CoInitialize()
        word = win32.DispatchEx("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(os.path.abspath(docx_path), ReadOnly=True)
        # ExportAsFixedFormat: kendali ukuran (OptimizeFor=1 layar,
        # DocStructureTags=False, tanpa bitmap font) — SaveAs default
        # menghasilkan PDF 4,3 MB untuk 5 halaman teks.
        doc.ExportAsFixedFormat(
            OutputFileName=os.path.abspath(pdf_path), ExportFormat=17,
            # OptimizeFor=0 (wdExportOptimizeForPrint): mempertahankan resolusi
            # gambar. OptimizeFor=1 (on-screen) menurunkan ke ~150 dpi sehingga
            # panel gambar SR tampak blur di PDF.
            OpenAfterExport=False, OptimizeFor=0, Range=0, Item=0,
            IncludeDocProps=True, KeepIRM=True, CreateBookmarks=1,
            DocStructureTags=False, BitmapMissingFonts=False,
            UseISO19005_1=False)
        doc.Close(False)
        word.Quit()
        return True
    except Exception as exc:
        print(f"[pdf] Word gagal: {exc}")
        return False


def build_pdf_reportlab(blocks, title: str, out_path: str, root: str):
    """PDF murni-Python (cadangan bila Word tidak ada)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, Paragraph, Preformatted, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    st = {
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceAfter=6),
        "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontSize=11.5, spaceAfter=5),
        "h4": ParagraphStyle("h4", parent=ss["Heading4"], fontSize=10.5, spaceAfter=4),
        "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=10, leading=14),
        "q": ParagraphStyle("q", parent=ss["BodyText"], fontSize=10, leading=14,
                            leftIndent=14, textColor=colors.HexColor("#334155")),
        "li": ParagraphStyle("li", parent=ss["BodyText"], fontSize=10, leading=13.5,
                             leftIndent=14, bulletIndent=4),
        "code": ParagraphStyle("code", parent=ss["Code"], fontSize=8, leading=10.5),
    }

    def esc(x: str) -> str:
        return (strip_inline(x).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;"))

    flow = [Paragraph(esc(title), ParagraphStyle("t", parent=ss["Title"], fontSize=17)),
            Paragraph(f"Dibuat otomatis dari Markdown · {datetime.now():%Y-%m-%d %H:%M}",
                      ParagraphStyle("s", parent=ss["BodyText"], fontSize=8.5,
                                     textColor=colors.HexColor("#475569"))),
            Spacer(1, 12)]

    for b in blocks:
        t = b["type"]
        if t == "heading":
            flow.append(Paragraph(esc(b["text"]), st[f"h{min(b['level'],4)}"]))
        elif t == "para":
            flow.append(Paragraph(esc(b["text"]), st["p"]))
            flow.append(Spacer(1, 4))
        elif t == "quote":
            flow.append(Paragraph(esc(b["text"]), st["q"]))
            flow.append(Spacer(1, 4))
        elif t == "list":
            for it in b["items"]:
                flow.append(Paragraph(esc(it), st["li"], bulletText="•" if not b["ordered"]
                                      else "–"))
            flow.append(Spacer(1, 4))
        elif t == "code":
            flow.append(Preformatted(b["text"], st["code"]))
            flow.append(Spacer(1, 6))
        elif t == "table":
            data = [[Paragraph(esc(c), st["p"]) for c in row] for row in b["rows"]]
            tbl = Table(data, repeatRows=1, hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            flow.append(tbl)
            flow.append(Spacer(1, 8))
        elif t == "image":
            p = os.path.join(root, b["path"]) if not os.path.isabs(b["path"]) else b["path"]
            if os.path.exists(p):
                try:
                    from PIL import Image as PILImage
                    with PILImage.open(p) as im:
                        w, h = im.size
                    width = min(16 * cm, 16 * cm)
                    flow.append(Image(p, width=width, height=width * h / w))
                    flow.append(Spacer(1, 8))
                except Exception as exc:
                    flow.append(Paragraph(f"[gambar gagal dimuat: {exc}]", st["p"]))
            else:
                flow.append(Paragraph(f"[gambar tidak ditemukan: {b['path']}]", st["p"]))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    SimpleDocTemplate(out_path, pagesize=A4, title=title,
                      leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm).build(flow)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Markdown → DOCX/PDF untuk draf TA")
    ap.add_argument("md", help="Berkas markdown sumber")
    ap.add_argument("--out", default=None, help="Path .docx keluaran")
    ap.add_argument("--pdf", action="store_true", help="Ikut menghasilkan PDF")
    ap.add_argument("--pdf-engine", choices=["word", "reportlab", "auto"],
                    default="auto")
    ap.add_argument("--title", default=None)
    ap.add_argument("--keep-emoji", action="store_true",
                    help="Pertahankan emoji (PDF Word akan membengkak ~4 MB)")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(args.md))
    text = open(args.md, encoding="utf-8").read()
    if not args.keep_emoji:
        text = neuter_emoji(text)
    blocks = parse_md(text)
    title = args.title or next((b["text"] for b in blocks if b["type"] == "heading"),
                               os.path.basename(args.md))
    # hindari judul dobel: buang heading pertama bila identik dengan judul
    norm = lambda s: re.sub(r"\s+", " ", strip_inline(s)).strip().lower()
    if blocks and blocks[0]["type"] == "heading" and norm(blocks[0]["text"]) == norm(title):
        blocks = blocks[1:]

    base = os.path.splitext(os.path.basename(args.md))[0]
    out_docx = args.out or os.path.join("results", "dokumen", f"{base}.docx")
    build_docx(blocks, title, out_docx, root)
    print(f"DOCX : {out_docx} ({os.path.getsize(out_docx)/1024:.1f} KB) · "
          f"{len(blocks)} blok")

    if args.pdf:
        pdf = os.path.splitext(out_docx)[0] + ".pdf"
        ok = False
        if args.pdf_engine in ("word", "auto"):
            ok = docx_to_pdf_word(out_docx, pdf)
        if not ok:
            print("[pdf] memakai reportlab (murni Python)")
            build_pdf_reportlab(blocks, title, pdf, root)
        print(f"PDF  : {pdf} ({os.path.getsize(pdf)/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())