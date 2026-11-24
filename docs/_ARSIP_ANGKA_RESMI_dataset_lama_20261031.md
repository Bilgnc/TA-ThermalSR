# ARSIP — ANGKA RESMI dataset LAMA (Landsat 9, QA_PIXEL)

> **JANGAN DIPAKAI UNTUK LAPORAN.** Berkas ini diarsipkan pada 2026-11-25.
> Angka di bawah berasal dari dataset **lama** (Landsat 9, `patches_qa`, patch 96x96),
> bukan dataset bersama pembimbing. Angka yang berlaku ada di **`docs/ANGKA_RESMI.md`**
> (dataset EE, exp_004, patch 256, PSNR 55,579 dB).
>
> Alasan dipertahankan: jejak historis protokol QA_PIXEL (DEC-016), pembanding bila
> pembimbing meminta kembali hasil dataset lama, dan reproduksi eksperimen lama.

**Status asli:** 2026-10-31 - dataset QA_PIXEL `dataset/processed/patches_qa`, protokol bicubic 4x

---

**Status:** 2026-10-31 · dataset **QA_PIXEL** `dataset/processed/patches_qa`, protokol **bicubic 4×**
**Aturan:** dokumen lain merujuk ke berkas ini. Jangan menulis angka dari ingatan.

## Protokol

| Butir | Nilai |
|---|---|
| Masking | **QA_PIXEL Collection 2** (bit 0–4, bitmask 31) — DEC-016 |
| Degradasi LR | **bicubic 4×** (`skimage order=3`, anti-aliasing) — DEC-014 |
| Patch | HR 96×96 ← LR 24×24 |
| Split | train **29.956** patch (2023) · val **24.593** patch (2024) |
| Ambang valid | ≥80% piksel sah per patch |
| Normalisasi | Celsius, `temp_min=-10`, `temp_max=100`, `data_range=1.0` |
| Seed / batch | 42 / **32 seragam** untuk ketiga model (DEC-016) |
| Evaluasi | `evaluate_final.py` / `evaluate_arch.py` pada **seluruh** val |

## Tabel utama (val 24.593 patch)

| Metode | Param | Epoch | PSNR (dB) | SSIM | MAE (ternorm.) | ≈ MAE °C | Gain vs bicubic |
|---|---|---|---|---|---|---|---|
| Nearest | — | — | 55,929 | 0,9848 | 0,00228 | 0,25 | −2,285 |
| Bilinear | — | — | 56,771 | 0,9889 | 0,00206 | 0,23 | −1,443 |
| **Bicubic** | — | — | **58,214** | 0,9916 | 0,00166 | 0,18 | — |
| ESPCN | 47.824 | 49 | 58,827 | 0,9932 | 0,00145 | 0,16 | +0,613 |
| EDSR | 1.191.568 | 49 | 59,756 | 0,9939 | 0,00132 | 0,15 | +1,542 |
| **ResidualThermalSR (Ours)** | 1.182.913 | **44** | **60,046** | **0,9942** | **0,00128** | **0,14** | **+1,832** |

val_loss terbaik: Ours 0,002477 · EDSR 0,002536 · ESPCN 0,002697.

## Uji berpasangan (24.593 patch; Wilcoxon p = 0)

| Pasangan | Δ mean | Δ median | Win-rate | r_rb |
|---|---|---|---|---|
| Ours − Bicubic | **+1,832** | +1,568 | **99,96%** | 1,000 |
| Ours − EDSR | **+0,290** | +0,230 | **92,1%** | 0,956 |
| Ours − ESPCN | +1,219 | +0,887 | 99,9% | 1,000 |
| Ours − Bilinear | +3,275 | +2,784 | 100,0% | 1,000 |
| Ours − Nearest | +4,117 | +3,501 | 99,96% | 1,000 |
| EDSR − Bicubic | +1,542 | +1,251 | 99,7% | 0,998 |
| ESPCN − Bicubic | +0,613 | +0,635 | 89,4% | 0,754 |

## Berkas bukti

| Isi | Berkas |
|---|---|
| Ours | `results/metrics/final_results_qa_val_full.json` (+ `.meta.json`) |
| EDSR | `results/metrics/final_results_edsr_qa_val_full.json` |
| ESPCN | `results/metrics/final_results_espcn_qa_val_full.json` |
| Per-patch | `results/metrics/per_patch_qa_val.npz` |
| Uji berpasangan | `results/metrics/paired_comparison_qa_val_full.json` |
| Analisis tekstur | `results/metrics/analisis_tekstur_qa.json` |
| Checkpoint | `outputs/checkpoints_qa/`, `outputs/checkpoints_cmp_edsr_qa/`, `outputs/checkpoints_cmp_espcn_qa/` |

## Jangan dikutip sebagai hasil sekarang

Angka **57,78 / 59,77 dB (+1,99)** berasal dari protokol DN-only (2026-10-29) dan
**51,74 / 57,04 (+5,30)** dari protokol subsampling (Oktober 2026). Keduanya sah
sebagai sejarah, bukan hasil kode dan data saat ini. Rincian: [[Protokol Lama vs Baru]].

## Cara menambah angka baru

1. Jalankan evaluasi dengan `--packed dataset/processed/patches_qa_packed` (cepat).
2. Pastikan sidecar `<metrik>.meta.json` terbentuk dan `verify_sidecar` → `cocok: True`.
3. Regenerasi Bab IV: `python backend/scripts/buat_bab4.py` (angka dibaca dari JSON).
4. Perbarui berkas ini dan [[ANGKA RESMI]].