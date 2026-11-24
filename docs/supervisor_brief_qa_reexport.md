# Ringkasan Permohonan Persetujuan — Ekspor Ulang Scene dengan Band `QA_PIXEL`

> **DOKUMEN HISTORIS — pra-dataset EE.**
> Angka yang berlaku sekarang: **PSNR 55,579 dB vs bicubic 54,067 dB (+1,513)**
> pada 904 patch uji, dataset EE (exp_004) — lihat `docs/ANGKA_RESMI.md`.
> Angka 59,77 / 57,78 dB di dokumen ini berasal dari protokol 2026-10-29 dan hanya
> berlaku sebagai catatan sejarah, bukan hasil yang dilaporkan.


**Proyek:** Thermal Image Super-Resolution (Landsat 9 C2 L2 `ST_B10` + ERA5) · wilayah Pulau Jawa
**Tanggal:** 18 Oktober 2026 · **Pengusul:** mahasiswa peneliti (penulis pertama)
**Status:** menunggu keputusan pembimbing · **Tidak ada aksi GEE yang dijalankan sebelum ada persetujuan**

---

## 1. Kondisi sekarang (fakta terukur)

| Item | Nilai | Sumber |
|---|---|---|
| Scene mentah | 20 scene (12× 2023, 8× 2024), **948,9 MB**, rata-rata 47,4 MB/scene | `dataset/raw/landsat_java/` |
| Band yang tersedia | **hanya `ST_B10`** — **tidak ada `QA_PIXEL`** | pembacaan GeoTIFF + validator |
| Cloud cover metadata | rata-rata **2,62 %** (min 0,05 %, maks 9,96 %) | `dataset/metadata/selected_scenes.json` |
| Patch dataset | train 32.616 · val 26.256 (**tanpa folder `mask/`**) | `dataset/processed/patches/` |
| Temuan validator | `CLOUD_QA_MISSING` pada setiap scene mentah | `upload_validator.check_cloud_qa()` |

**Inti masalahnya:** metadata `CLOUD_COVER` menyatakan hampir bebas awan (rata-rata 2,62 %), tetapi mosaik peta penuh masih berlubang — 11,6 % kanvas tidak punya scene penutup dan sisa lubang adalah awan. Artinya **metadata cloud cover tidak cukup** untuk menyatakan piksel layak; yang dibutuhkan adalah deteksi per piksel lewat `QA_PIXEL`. Selain itu, modul *cloud masking* sudah terpasang tetapi pada data sekarang hanya berjalan di jalur "validitas DN" (fill/NoData) — awan, cirrus, dan bayangan awan **tidak** terdeteksi.

## 2. Usulan yang diminta disetujui

Ekspor ulang 20 scene yang sama dengan **dua band**: `ST_B10` **dan** `QA_PIXEL`, ditambah produk `ST_B10` yang sudah di-mask di Earth Engine.

* **Berkas mentah tidak diubah.** Semua keluaran baru masuk folder turunan:
  `dataset/interim/cloud_masked/` (produk ter-mask + band QA),
  `dataset/metadata/cloud_reports/` (laporan audit per scene),
  `outputs/cloud_qc/` (ringkasan QC).
* Aturan mask tercatat di laporan: fill, dilated cloud, cirrus, cloud, cloud shadow (bitmask 31); snow nonaktif (konteks Indonesia); saturasi TIR-1 ditandai eksplisit.
* Piksel awan **tidak diisi nilai apa pun** — yang dilakukan *cloud masking*, bukan *cloud removal*/inpainting. Hasil composite lintas-waktu hanya boleh berlabel "temporal composite" dan statusnya tetap `PENDING_SUPERVISOR_APPROVAL`.

## 3. Dampak ke angka laporan

Angka Bab IV saat ini (val penuh 26.256 patch):

| Model | PSNR | SSIM | MAE |
|---|---|---|---|
| ResidualThermalSR (utama) | 57,04 dB | 0,9893 | 0,00187 |
| EDSR | 56,78 dB | 0,9900 | 0,00179 |
| ESPCN | 56,33 dB | 0,9897 | 0,00187 |
| Bicubic | 51,74 dB | 0,9771 | 0,00371 |

Angka ini berasal dari patch yang dibangun **sebelum** mask QA tersedia. Setelah dataset dibangun ulang dengan mask:

* patch dengan piksel valid < 0,80 **ditolak** → jumlah patch train/val akan berubah (belum dapat diprediksi sebelum data QA benar-benar dibaca — tidak akan dijanjikan angka baru di muka);
* loss, normalisasi, dan metrik hanya memakai piksel valid → angka PSNR/SSIM/MAE **akan bergeser**, arah pergeseran belum bisa diklaim;
* angka pra-mask **tetap disimpan dan dilaporkan sebagai pembanding** (tidak dihapus).

## 4. Biaya (semua terukur, bukan perkiraan)

| Tahap | Biaya | Dasar |
|---|---|---|
| Ekspor GEE | 60 task (3 task × 20 scene: mentah, ter-mask, QA) | pola ekspor + laporan `--dry-run` (20 laporan sudah dibuat) |
| Ukuran unduhan | ± 1,0–1,9 GB (≈ 2 berkas baru/scene, mengikuti 47,4 MB rata-rata `ST_B10`) | estimasi ukuran, dicek saat batch pertama |
| Preprocessing ulang + mask | **± 11,8 menit** (35,3 s/scene, terukur pada 4 scene) | pengukuran nyata |
| Retraining 3 model (50 epoch, protokol identik) | **± 5,2 jam** — utama 55,5 mnt + ESPCN 62,4 mnt + EDSR 193,6 mnt | log training |
| Evaluasi val penuh (26.256 patch) | ± 71 detik per model | pengukuran evaluasi |
| Disk | aman — **237,5 GB bebas** | `df` |

## 5. Risiko & mitigasi

1. **Project GEE masih error `serviceusage.services.use`** → butuh grant IAM sebelum eksekusi; tanpa itu ekspor tidak bisa jalan.
2. **Kuota & antrean task GEE/Drive** → jalankan **1 scene uji lebih dulu**, verifikasi laporan + valid fraction, baru lanjut 19 scene.
3. **Angka laporan berubah** → versi pra-mask diarsipkan sebagai pembanding; perubahan dijelaskan di Bab III/IV, bukan disembunyikan.
4. **Klaim berlebihan** → tidak akan ada klaim "cloud-free" selama `QA_PIXEL` belum terbukti ada; validasi klaim dilakukan setelah data benar-benar dibaca.

## 6. Keputusan yang dimohonkan

| # | Keputusan | Pilihan |
|---|---|---|
| 1 | Ekspor ulang 20 scene dengan `ST_B10` + `QA_PIXEL` | setujui / tunda |
| 2 | Rebuild dataset bermask + retraining 3 model (± 5,2 jam) | setujui / tunda |
| 3 | *Cloud-free temporal composite* (median lintas-waktu) | setujui / tetap nonaktif |
| 4 | Angka Bab IV digantikan angka pasca-mask (versi pra-mask dilampirkan sebagai pembanding) | setujui / pertahankan pra-mask |

## 7. Lampiran (sudah tersedia, dapat diverifikasi)

* `docs/cloud_masking.md` — definisi, aturan bit, urutan pipeline, batasan scene tunggal.
* `docs/decision_log.md` — DEC-011 (masking aktif), DEC-012 (composite pending), DEC-013 (dataset dinamis = `FUTURE_SCOPE`).
* Implementasi: `backend/src/data/cloud_masking.py`, `backend/scripts/export_java_gee.py` (`--dry-run`).
* Bukti uji: `tests/test_cloud_masking.py` **32 passed**; seluruh suite **225 passed, 2 warnings**.
* Laporan rencana ekspor: `dataset/metadata/cloud_reports/*_cloud_export.json` (20 berkas), `outputs/cloud_qc/ge_export_summary.json`.