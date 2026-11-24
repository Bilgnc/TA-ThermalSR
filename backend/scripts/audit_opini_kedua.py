"""Audit opini kedua: ag/gemini-4-argon, teks + SEMUA gambar.

Mengirim dokumen gabungan Bab I-IV beserta 9 gambar ke model multimodal,
meminta audit teks yang lebih detail dan audit visual per gambar.
Hasil mentah disimpan ke results/dokumen/AUDIT_gemini4argon_<tanggal>.md
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import urllib.request
from datetime import date

from PIL import Image

ROOT = r"G:\TA\Anthel"
DOC = os.path.join(ROOT, "Obsidian", "10_Paper", "Laporan TA - Bab I-IV.md")
GAMBAR_DIR = os.path.join(ROOT, "Obsidian", "10_Paper", "gambar")
OUT = os.path.join(ROOT, "results", "dokumen", f"AUDIT_gemini4argon_{date.today():%Y%m%d}.md")

FIGURES = [
    ("Gambar 1.1", "gambar_1_1_peta_wilayah.png", "Peta wilayah kajian"),
    ("Gambar 3.1", "gambar_3_1_arsitektur.png", "Arsitektur ResidualThermalSR"),
    ("Gambar 3.2", "gambar_3_2_pipeline.png", "Pipeline penelitian"),
    ("Gambar 3.3", "gambar_3_3_qc_awan.png", "Contoh quality control / cloud masking"),
    ("Gambar 4.1", "gambar_4_1_kurva_latih.png", "Kurva pelatihan"),
    ("Gambar 4.2", "gambar_4_2_perbandingan.png", "Perbandingan kualitatif antar-model"),
    ("Gambar 4.3", "gambar_4_3_uji_berpasangan.png", "Distribusi selisih PSNR per patch"),
    ("Gambar 4.4", "gambar_4_4_peta_jawa.png", "Peta suhu permukaan Jawa hasil SR 4x"),
    ("Gambar 4.5", "gambar_4_5_gui.png", "Antarmuka purwarupa"),
]


def b64(path: str, max_px: int = 1200) -> tuple[str, int, int]:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode(), im.width, im.height


ANGKA = """ANGKA RESMI (acuan):
- Patch 29.956 latih, 24.593 validasi, total 54.549; 20 scene (12 scene 2023, 8 scene 2024)
- Bicubic 58,214 dB / SSIM 0,9916 / MAE 0,00166 / median 63,904
- ESPCN 58,827 / 0,9932 / 0,00145 (47.824 param, epoch 49)
- EDSR 59,756 / 0,9939 / 0,00132 (1.191.568 param, epoch 49)
- ResidualThermalSR 60,046 / 0,9942 / 0,00128 (1.182.913 param, epoch 44)
- Selisih vs bicubic +1,832 dB; 99,96% patch menang (10 kalah); vs EDSR +0,290 (92,09%); vs ESPCN +1,219 (99,89%)
- rho tekstur-PSNR -0,886; rho tekstur-selisih +0,569
- Peta v11: 9.026 x 2.983 piksel, 9.220.809 piksel valid, rata-rata 33,45 C, 95,4% dalam 18-48 C
- Waktu latih 35,1 / 36,6 / 7,2 menit; evaluasi 9,9 menit; batch 32; seed 42; 50 epoch
- DILARANG sebagai hasil berlaku: 57,04 dB, 59,77 dB, 51,74 dB, +5,30 dB, 26.256, 30.102, 26.335."""


def main() -> int:
    env = os.path.join(os.environ.get("LOCALAPPDATA", ""), "hermes", ".env")
    key = None
    for line in open(env, encoding="utf-8", errors="ignore"):
        if line.startswith("INFERHUB_API_KEY"):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("INFERHUB_API_KEY tidak ditemukan")

    dok = open(DOC, encoding="utf-8").read()

    instruksi = f"""Kamu reviewer eksternal: penguji sidang Teknik Elektro + reviewer jurnal.
Tugasmu menemukan kesalahan yang BELUM tertangkap pada audit sebelumnya. Audit
pertama (model lain) sudah menemukan dan sudah diperbaiki: abstrak EN angka lama,
epoch model, loss "Masked MSE", pustaka kotor, VRAM 6 GB, rho 300x, caption 31 epoch,
Gambar 4.5 hilang, pseudo-replikasi. JANGAN mengulang temuan itu kecuali masih ada
sisa yang benar-benar belum beres.

{ANGKA}

Yang saya kirim: (1) teks lengkap Bab I-IV dalam Markdown, (2) sembilan gambar
dengan label nomor dan caption.

TUGAS A — TEKS (cari yang terlewat)
A1. Angka/frasa yang masih tidak konsisten dengan daftar angka resmi, termasuk
    pembulatan, persentase, satuan, dan pemisah desimal/ribuan.
A2. Klaim yang melampaui bukti atau bertentangan dengan keterbatasan yang diakui.
A3. Logika metodologi yang bolong (mis. urutan langkah, definisi patch, normalisasi,
    peran ERA5, pemilihan scene, justifikasi 4x).
A4. Struktur: apakah setiap subbab menjawab pertanyaan yang dijanjikan judulnya.
A5. Sitasi: klaim tanpa rujukan, rujukan tanpa klaim, penomoran tidak berurutan.
A6. Kalimat ambigu/terlalu panjang (maks 8, sebut kutipannya).

TUGAS B — GAMBAR (ini bagian terpenting; periksa satu per satu)
Untuk SETIAP gambar, nilai:
B1. Ketajaman dan kelayakan cetak (apakah teks/sumbu terbaca pada lebar 15,5 cm).
B2. Kelengkapan: judul, label sumbu + satuan, legenda, colorbar, skala, penanda.
B3. Konsistensi ISI gambar dengan caption dan teks: judul, angka, jumlah panel,
    nama metode, rentang suhu, nomor gambar.
B4. Cacat visual: panel gelap/kosong, teks terpotong, overlay menimpa data,
    colorbar menyesatkan, sumbu tanpa satuan, label tumpang tindih.
B5. Apakah gambar benar-benar mendukung klaim yang menyertainya.
Berikan satu baris verdikt per gambar: LAYAK / PERBAIKI (alasan singkat).

TUGAS C — KESELARASAN GAMBAR vs TEKS
C1. Apakah semua gambar yang dirujuk benar-benar ada, dan sebaliknya?
C2. Apakah nomor gambar di teks cocok dengan caption dan Daftar Gambar?
C3. Apakah ada angka di dalam gambar yang berbeda dari tabel/teks?

ATURAN
- Kutip bukti: nomor baris untuk teks, "Gambar X" + lokasi untuk visual.
- Jangan mengarang angka atau referensi. Ragu = tulis "PERLU VERIFIKASI".
- Bahasa Indonesia, ringkas, tanpa pujian.
- Pisahkan: Kritis / Mayor / Minor.

FORMAT KELUARAN
1. VERDIKT (maks 5 baris)
2. TABEL TEMUAN TEKS: ID | Tingkat | Lokasi | Kutipan | Masalah | Perbaikan
3. TABEL AUDIT GAMBAR: Gambar | Verdikt | Masalah visual | Perbaikan
4. TABEL KESELARASAN GAMBAR-TEKS
5. LIMA PERBAIKAN PRIORITAS
6. HAL YANG SUDAH BENAR (maks 6)
"""

    content = [{"type": "text", "text": instruksi + "\n\n=== TEKS DOKUMEN ===\n" + dok}]
    for nomor, nama, caption in FIGURES:
        p = os.path.join(GAMBAR_DIR, nama)
        if not os.path.exists(p):
            print("lewati (tidak ada):", nama)
            continue
        b, w, h = b64(p)
        content.append({"type": "text",
                        "text": f"\n=== {nomor}: {caption} — berkas {nama} ({w}x{h} px) ==="})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}})

    body = {"model": "ag/gemini-4-argon", "max_tokens": 9000, "temperature": 0,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(
        "https://api.inferhub.dev/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    ch = d["choices"][0]
    jawab = ch["message"].get("content") or ""
    usage = d.get("usage", {})
    print(f"selesai {time.time()-t0:.1f}s | finish {ch.get('finish_reason')} | "
          f"token {usage.get('total_tokens')} | biaya ${usage.get('cost', 0):.4f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(f"# Audit opini kedua — ag/gemini-4-argon\n\n"
                f"- dibuat: {date.today():%Y-%m-%d}\n"
                f"- dokumen: `Laporan TA - Bab I-IV.md`\n"
                f"- gambar diperiksa: {len(FIGURES)}\n"
                f"- token: {usage.get('total_tokens')} · biaya: ${usage.get('cost', 0):.4f}\n\n---\n\n")
        f.write(jawab)
    print("tersimpan:", OUT)
    print("\n--- ringkas 2500 char ---\n")
    print(jawab[:2500])
    return 0


if __name__ == "__main__":
    sys.exit(main())