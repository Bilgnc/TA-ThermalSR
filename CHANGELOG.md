# Changelog

Perubahan yang berarti pada kode, data, dan angka penelitian. Format mengikuti
[Keep a Changelog](https://keepachangelog.com/id/1.1.0/); versi mengikuti tanggal kerja,
bukan semver, karena ini proyek penelitian bukan pustaka.

Alasan berkas ini ada: angka resmi penelitian pernah **berubah** (dataset lama 60,046 dB →
dataset EE 55,579 dB). Tanpa catatan, tidak ada cara mengetahui kapan angka berubah dan
mengapa. Setiap perubahan angka wajib dicatat di sini **dan** di `docs/ANGKA_RESMI.md`.

## [2026-11-26] — pengulangan seed, integritas sitasi, dan alat pemeriksaan

### Ditambahkan
- **Pengulangan 3 seed** model utama (42/43/44): PSNR **55,583 ± 0,006 dB**, selisih
  **+1,516 ± 0,006 dB** terhadap bicubic, menang 904/904 pada ketiga seed, rentang
  antar-seed 0,010 dB. Naskah §4.9.7 + Tabel 4.8. Artefak: `results/exp_004/multi_seed.json`,
  `eval_test_s{42,43,44}.json`, `per_patch_s{42,43,44}.npz`.
- Opsi `--seed` pada `train_exp_001.py`, **wajib** disertai `--checkpoint-dir` terpisah
  (tanpa itu skrip menolak, karena akan menimpa checkpoint resmi).
- Opsi `--dump-per-patch` pada `evaluate_ee_patches.py` (metrik per patch → `.npz`).
- `backend/scripts/analisis_multi_seed.py` — agregasi rerata/std/rentang antar-seed.
- `backend/scripts/ekspor_tabel_csv.py` → `tabel_4_1`…`tabel_4_5` dalam CSV, agar pembimbing
  dapat memeriksa angka tanpa membaca JSON bertingkat.
- `scripts/reproduce.sh` — rantai sekali jalan (praproses → latih → evaluasi → analisis →
  CSV → pemeriksaan angka), dengan mode `--dari-evaluasi` dan `--cek`.
- `CHANGELOG.md` (berkas ini).
- Indeks 28 keputusan di kepala `docs/decision_log.md`.
- Subbab Bab II **2.8–2.10** (taksonomi pendekatan, posisi penelitian + Tabel 2.2,
  kerangka pemikiran) beserta **Tabel 2.1** dan **Tabel 2.2**.
- Sitasi **[24] RCAN**, **[25] SwinIR**, **[26] SRGAN** — sebelumnya disebut tanpa rujukan.
- Tes penjaga: `test_paper_citations` (8), `test_multi_seed_guard` (3),
  `test_multi_seed_report` (4), `test_tabel_csv` (8), `test_decision_log_index` (4).
- `outputs/checkpoints/README.md` — peta checkpoint resmi vs arsip (lokal, tidak di git).

### Diubah
- **Angka resmi tetap 55,579 dB (seed 42)** meskipun seed 44 sedikit lebih tinggi (55,590);
  seed 42 dipilih sebelum pengulangan, bukan karena hasilnya terbaik. Alasan ditulis di §4.9.7.
- §4.9.5 butir 6, §4.9.6, §4.11, §5.1, §5.3 disesuaikan: keterbatasan "satu seed" menjadi
  "seed tunggal pada **pembanding**" (ESPCN/VDSR/EDSR belum diulang).
- **DEC-028** baru: ERA5-Land tidak dipakai sebagai kanal masukan (±11 km vs target 30 m,
  praktis konstan di dalam patch 256²), menandai `Supersedes: DEC-006` yang masih BLOCKED.
  Naskah sebelumnya merujuk **DEC-021** untuk hal ini — nomor yang salah.
- `.gitattributes`: normalisasi akhir baris + penanda biner (`.npz`, `.pth`, `.png`, `.pdf`, …);
  `*.bat` tetap CRLF.
- `.gitignore`: artefak angka di `results/exp_004/` (JSON/NPZ/CSV) kini **dilacak** agar punya
  riwayat git; gambar dan dokumen tetap diabaikan.
- `docs/decision_log.md`: DEC-013 dipindah ke urutan yang benar (sebelumnya setelah DEC-016).
- `tools/graphify_tidy_view.py`, `tools/obsidian_graph_tidy.py` dipindah dari `scripts/`
  (alat pengelola tampilan vault, bukan bagian pipeline penelitian).
- Seluruh naskah dinormalkan ke akhir baris LF.

### Diperbaiki
- Penjaga `--seed` semula diletakkan setelah pengaman uji-cepat, sehingga `--epochs 1`
  memicu pesan yang salah; dipindah ke depan.
- Entri Daftar Pustaka [24]–[26] semula ditulis tanpa baris kosong sehingga **menyatu**
  di ekspor DOCX (hanya 24 entri tercetak); kini dijaga tes.
- Blok angka pada naskah sempat ditulis dengan titik desimal (naskah memakai koma).

## [2026-11-25] — audit menyeluruh dan pembersihan repo

### Ditambahkan
- `LICENSE` (MIT verbatim) + `NOTICE.md` (batas cakupan) + `CONTRIBUTING.md` +
  `CITATION.cff` + `.env.example`.
- **CI GitHub Actions** (`.github/workflows/ci.yml`): pytest di ubuntu-latest/Python 3.12,
  dengan penjaga "tidak boleh 0 tes terkumpul" dan "jumlah tes harus sama dengan README".
- `tests/test_figure_text_parity.py` — menolak istilah dataset lama pada teks gambar.
- `tests/test_qa_sidecar_portability.py` — kasus `.tif` vs `.TIF`.
- `docs/audit_keseluruhan_20261125.md` (46 temuan) dan ringkasannya di vault.
- Label **ARSIP** pada 13 dokumen lama yang masih memuat angka 60,05 dB.

### Diubah
- GUI resmi menjadi `frontend/app_hasil_ee.py` (dataset EE, exp_004, port 8502);
  `frontend/app.py` ditandai **LEGACY** dengan banner peringatan.
- `docs/ANGKA_RESMI.md` diganti versi dataset EE; dua versi lama diarsipkan dengan nama
  yang menyatakan "ARSIP — JANGAN DIPAKAI".
- 36 skrip mati + 12 config duplikat dipindahkan ke `_arsip/` (bukan dihapus, agar jejak
  percobaan yang gagal tetap dapat diperiksa).
- `requirements.txt` (+`earthengine-api`), `pytest.ini` (tanpa `legacy/`),
  `python_requires >= 3.10`.
- Gambar 3.1 dan 3.2 diregenerasi dari artefak — versi lama masih menggambarkan dataset
  Landsat 9 (patch 96, `QA_PIXEL`, "epoch 44").

### Diperbaiki
- `find_qa_sidecar()` tidak menemukan sidecar `.TIF` huruf besar di Linux (hanya bekerja
  di Windows karena filesystem tidak peka huruf) — ditemukan CI pada run pertama.

### Dihapus / dipindahkan keluar repo
- `TA_Meet/` (8,4 GB) dan `dataset_backup_20261117.tar` (7,6 GB) → `G:/TA/_arsip_media/`.

## [2026-11-18] — resep pembimbing dan pembanding

### Diubah
- **Angka resmi pindah ke dataset EE** (`patches_ee_256`, Landsat 8 C2 L2): PSNR
  **55,579 dB** vs bicubic **54,067 dB** (+1,513) pada **904** patch uji Jawa Timur.
  Angka dataset lama (60,046 dB, Landsat 9, 24.593 patch validasi) menjadi **arsip**.
- Resep pelatihan mengikuti arahan pembimbing: **L1 + AdamW + lr 5×10⁻⁴** (DEC-026).

### Ditambahkan
- Model pembanding ESPCN, VDSR, EDSR dengan resep adil (lr 1×10⁻⁴ + grad-clip 1.0 untuk
  EDSR, yang divergen pada 5×10⁻⁴).
- `docs/perbandingan_arsitektur_EE_20261118.md`, `docs/hasil_exp_004_20261118.md`.

## [2026-11-17] — dataset dari pembimbing

### Ditambahkan
- Analisis dataset EE (31 berkas, ±931 MB): 548 patch 256² penuh, 11/15 scene hanya 4–15 %
  valid, NDVI di luar [−1,1], LST hingga +83 °C, tanpa band `QA_PIXEL`.
- `backend/scripts/preprocess_ee_patches.py`, `qa_ee_exports.py`, `evaluate_ee_patches.py`.
- Eksperimen patch: 256/128 (2.460 patch) dan 96/48 (5.499 patch).

### Dicatat
- **Ekspor ulang dataset v2 DITUNDA** (DEC-027): mosaic tanggal-sama hanya menutup 13,1 %
  bbox Jawa Tengah; cakupan ~98 % baru tercapai dengan jendela ≥8 hari, yang mengubah
  definisi "satu tanggal". Menunggu keputusan pembimbing.

## [2026-10-31] — dataset lama (arsip)

PSNR 60,046 dB pada 24.593 patch validasi, Landsat 9, patch 96, mask `QA_PIXEL`.
**Tidak lagi dipakai** sebagai angka laporan; dipertahankan sebagai jejak protokol
(`docs/_ARSIP_ANGKA_RESMI_dataset_lama_20261031.md`).
