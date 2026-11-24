# ARSIP — ANGKA RESMI (versi 2026-10-29, dataset bicubic)

> **JANGAN DIPAKAI UNTUK LAPORAN.** Berkas ini diarsipkan pada 2026-11-25 dan
> digantikan oleh `docs/ANGKA_RESMI.md` (dataset EE, exp_004).
> Versi ini memakai `dataset/processed/patches_bicubic` tanpa QA_PIXEL.
>
> Alasan dipertahankan: jejak historis urutan protokol (subsampling -> DN-only ->
> bicubic -> QA_PIXEL -> dataset EE).

**Status asli:** 2026-10-29 - protokol bicubic 4x, dataset `dataset/processed/patches_bicubic`

---

**Status:** 2026-10-29 · protokol **bicubic 4×**, dataset `dataset/processed/patches_bicubic`
**Aturan:** dokumen lain merujuk ke berkas ini. Jangan menulis angka dari ingatan.

## Protokol

| Butir | Nilai |
|---|---|
| Degradasi LR | **bicubic 4×** (`skimage order=3`, anti-aliasing) — DEC-014 |
| Patch | HR 96×96 ← LR 24×24 |
| Split | train 30.102 patch (11 scene) · val 26.335 patch (8 scene) |
| Masking | piksel awan/fill/NaN **tidak** dihitung (loss & metrik) |
| Normalisasi | Celsius, `temp_min=-10`, `temp_max=100`, `data_range=1.0` |
| Seed | 42 |
| Evaluasi | `evaluate_final.py` / `evaluate_arch.py` pada **seluruh** val |

## Tabel utama (val 26.335 patch)

| Metode | Param | PSNR (dB) | Median PSNR | SSIM | MAE (ternorm.) | ≈ MAE °C | Gain vs bicubic |
|---|---|---|---|---|---|---|---|
| Nearest | — | 55,254 | — | 0,9841 | 0,00238 | 0,26 | −2,527 |
| Bilinear | — | 56,239 | — | 0,9887 | 0,00212 | 0,23 | −1,543 |
| **Bicubic** | — | **57,782** | 61,100 | **0,9915** | **0,00170** | **0,19** | — |
| ESPCN | 47.824 | 58,388 | 61,284 | 0,9927 | 0,00149 | 0,16 | +0,613 |
| EDSR | 1.191.568 | 59,381 | 63,668 | 0,9937 | 0,00135 | 0,15 | +1,604 |
| **ResidualThermalSR (Ours)** | 1.182.913 | **59,768** | **64,407** | **0,9942** | **0,00129** | **0,14** | **+1,985** |

Epoch terbaik: Ours 21 · EDSR 48 · ESPCN 50.

## Uji berpasangan (26.335 patch; Wilcoxon p ≈ 0)

| Pasangan | Δ mean | Δ median | Win-rate | r_rb |
|---|---|---|---|---|
| Ours − Bicubic | +1,985 | +1,711 | 99,9% | 0,999 |
| Ours − EDSR | **+0,388** | +0,284 | **90,9%** | 0,938 |
| Ours − ESPCN | +1,380 | +1,100 | 99,7% | 0,999 |
| Ours − Bilinear | +3,528 | +3,113 | 100,0% | 0,999 |
| Ours − Nearest | +4,513 | +4,073 | 99,8% | 0,999 |
| EDSR − Bicubic | +1,604 | +1,346 | 99,6% | 0,987 |
| ESPCN − Bicubic | +0,613 | +0,598 | 85,7% | 0,752 |

## Berkas bukti

| Isi | Berkas |
|---|---|
| Ours | `results/metrics/final_results_bicubic_val_full.json` (+ `.meta.json`) |
| EDSR | `results/metrics/final_results_edsr_bicubic_val_full.json` |
| ESPCN | `results/metrics/final_results_espcn_bicubic_val_full.json` |
| Per-patch 3 model | `results/metrics/per_patch_*_bicubic_val.npz` |
| Uji berpasangan | `results/metrics/paired_comparison_bicubic_val_full.json` + `_per_patch.npz` |
| Checkpoint | `outputs/checkpoints_bicubic/`, `outputs/checkpoints_cmp_edsr_bicubic/`, `outputs/checkpoints_cmp_espcn_bicubic/` |
| Gambar G4/G6 | `results/figures/perbandingan_visual_4x_val_20261029_1323.png`, `uji_berpasangan_val_20261029_1337.png` |

## Jangan dikutip sebagai hasil sekarang

Angka **57,04 dB (bicubic 51,74; +5,30 dB)** dan semua turunannya berasal dari
**protokol lama (subsampling, 26.256 patch)**. Angka itu sah sebagai sejarah, bukan
sebagai hasil kode saat ini. Rincian perbedaan: `Obsidian/09_Results/Protokol Lama vs Baru.md`.

## Cara menambah angka baru

1. Jalankan evaluasi dengan `--packed dataset/processed/patches_bicubic_packed` (cepat).
2. Pastikan sidecar `<metrik>.meta.json` terbentuk (`verify_sidecar` → `cocok: True`).
3. Perbarui tabel di berkas ini **dan** dokumen yang memakai angkanya.