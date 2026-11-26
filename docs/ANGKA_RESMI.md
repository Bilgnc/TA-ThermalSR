# ANGKA RESMI (sumber tunggal)

**Berlaku sejak 2026-11-20** · dataset **EE** (bersama dari pembimbing),
`dataset/processed/ee_patches_256`, resep **L1 + AdamW + 5×10⁻⁴** (DEC-026),
split **spasial per provinsi**.

**Aturan:** dokumen lain merujuk ke berkas ini. Jangan menulis angka dari ingatan.
Seluruh nilai di bawah diambil dari `results/exp_004/analisis_bab4.json` dan
`results/exp_004/eval_*.json`.

> Versi dataset lama (Landsat 9, QA_PIXEL) sudah diarsipkan:
> `docs/_ARSIP_ANGKA_RESMI_dataset_lama_20261031.md` dan
> `docs/_ARSIP_ANGKA_RESMI_20261029.md`. **Jangan dikutip untuk laporan.**

---

## Protokol

| Butir | Nilai |
|---|---|
| Dataset | `EE_Downloads-20261117T080352Z-1-001/EE_Downloads` — Landsat 8 C2 L2, 15 scene (3 area × 5 tanggal, 2020–2025) |
| Band | `ST_B10` (termal) + NDVI (band pendamping, **tidak** dipakai sebagai masukan) |
| Masking | rentang fisik LST **250–345 K** — **tanpa QA_PIXEL** (tidak diekspor) |
| Degradasi LR | bicubic 4× (`skimage order=3`, anti-aliasing) |
| Patch | HR **256×256** ← LR **64×64**, stride 128, min valid **90%** |
| Split | **1.232** latih (Jawa Barat) · **324** validasi (Jawa Tengah) · **904** uji (Jawa Timur) |
| Normalisasi | −10…90 °C (lebar 100 °C), `data_range = 1.0` |
| Loss / optimizer / lr | **L1** (mask-aware) · **AdamW** (wd 1×10⁻⁴) · **5×10⁻⁴** |
| Batch / seed | 8 · 42 |
| Model pembanding | lr 1×10⁻⁴ + grad-clip 1,0 (pengecualian terdokumentasi) |

---

## Tabel utama — uji 904 patch (Jawa Timur)

| Metode | Param | Epoch | PSNR (dB) | Median | SSIM | MAE | ≈ MAE °C | Gain vs bicubic |
|---|---|---|---|---|---|---|---|---|
| Nearest | — | — | 51,730 | 45,862 | 0,9783 | 0,002876 | 0,288 | −2,337 |
| Bilinear | — | — | 52,671 | 46,994 | 0,9836 | 0,002610 | 0,261 | −1,396 |
| **Bicubic** | — | — | **54,067** | 48,747 | 0,9871 | 0,002123 | 0,212 | — |
| ESPCN | 47.824 | 47 | 52,894 | 49,219 | 0,9874 | 0,002146 | 0,215 | −1,173 |
| VDSR | 665.921 | 7 | 54,043 | 48,744 | 0,9871 | 0,002124 | 0,212 | −0,024 |
| EDSR | 1.191.568 | 48 | 54,285 | 50,245 | 0,9895 | 0,001832 | 0,183 | +0,218 |
| **ResidualThermalSR** | **1.182.913** | **19** | **55,579** | **50,614** | **0,9904** | **0,001686** | **0,169** | **+1,513** |

Simpangan baku PSNR: nearest 10,61 · bilinear 10,43 · bicubic 10,34 · EDSR 9,33 ·
model **10,35**.

---

## Uji berpasangan (904 patch, Wilcoxon signed-rank)

| Pasangan | Δ mean | Δ median | Win-rate | p | r_rb |
|---|---|---|---|---|---|
| Ours − Bicubic | **+1,513** | +1,419 | **100,00%** | 1,5×10⁻¹⁴⁹ | 1,000 |
| Ours − VDSR | +1,537 | +1,473 | 100,00% | 1,5×10⁻¹⁴⁹ | 1,000 |
| Ours − EDSR | **+1,294** | +0,501 | **100,00%** | 1,5×10⁻¹⁴⁹ | 1,000 |
| Ours − ESPCN | +2,685 | +1,612 | 100,00% | 1,5×10⁻¹⁴⁹ | 1,000 |
| EDSR − Bicubic | +0,218 | +0,586 | 58,50% | 5,7×10⁻⁹ | +0,224 |
| VDSR − Bicubic | −0,024 | −0,001 | 7,10% | 2,2×10⁻¹³⁰ | −0,933 |
| ESPCN − Bicubic | −1,173 | −0,102 | 48,00% | 2,7×10⁻²⁷ | −0,416 |

Sebaran selisih Ours − Bicubic: p1 **+0,531**, p99 +2,937, terburuk **+0,243**,
**0 dari 904 patch kalah**.

---

## Per tanggal (uji, Jawa Timur)

| Tanggal | n | Bicubic | Ours | Δ |
|---|---|---|---|---|
| 2021-07-25 | 80 | 56,710 | 58,085 | +1,376 |
| 2022-08-22 | 629 | 52,647 | 54,205 | +1,558 |
| 2023-08-16 | 66 | 57,512 | 58,988 | +1,476 |
| 2024-08-18 | 61 | 57,309 | 58,867 | +1,557 |
| 2025-07-20 | 68 | 57,840 | 59,084 | +1,244 |

---

## Analisis tekstur (400 patch merata dari 904)

ρ(tekstur, PSNR bicubic) = **−0,874** · ρ(tekstur, selisih) = **+0,055**

| Kelompok tekstur | n | Bicubic | Ours | Δ |
|---|---|---|---|---|
| 20% paling halus | 80 | 66,31 | 67,65 | +1,33 |
| 20–40% | 80 | 63,61 | 65,11 | +1,51 |
| 40–60% | 80 | 50,05 | 51,70 | +1,65 |
| 60–80% | 80 | 45,83 | 47,60 | +1,77 |
| 20% paling bertekstur | 80 | 43,74 | 45,08 | +1,34 |

Selisih **datar** di semua kuintil. Berbeda dari dataset lama (ρ = +0,569):
**klaim "unggul di patch bertekstur" tidak berlaku pada dataset ini.**

---

## Biaya komputasi

| Model | Param | Waktu latih | s/epoch | ms/patch |
|---|---|---|---|---|
| ESPCN | 47.824 | 1,9 menit | 2,1 | 0,10 |
| **ResidualThermalSR** | 1.182.913 | **8,0 menit** | 16,6 | 2,20 |
| EDSR | 1.191.568 | 8,2 menit | 9,8 | 2,28 |
| VDSR | 665.921 | 19,9 menit | 69,8 | 18,38 |

Puncak VRAM pelatihan model utama: **0,94 GB** dari 12 GB (batch 8, patch 256²).

---

## Bukti

| Isi | Berkas |
|---|---|
| Analisis agregat | `results/exp_004/analisis_bab4.json` |
| Metrik per patch | `results/exp_004/analisis_bab4_perpatch.npz` |
| Evaluasi model utama | `results/exp_004/eval_test.json` |
| Evaluasi pembanding | `results/exp_004/eval_cmp_{edsr,vdsr,espcn}.json` |
| Metrik per patch (eval) | `results/exp_004/per_patch_test.npz` |
| Checkpoint | `outputs/checkpoints/exp_004/`, `cmp_ee4c_{edsr,vdsr,espcn}/` |
| Gambar | `results/perbandingan_arsitektur_ee.png`, `results/perbandingan_baseline_ee.png`, `Obsidian/10_Paper/gambar/gambar_4_*_ee.png` |

Naskah: `Obsidian/10_Paper/Laporan TA - LENGKAP (Dataset EE).md`

---

## Pengulangan multi-seed (tahap 12, 2026-11-26)

Model utama diulang pada 3 seed (resep identik, split uji sama, 904 patch):
**55,583 ± 0,006 dB** PSNR, selisih **+1,516 ± 0,006 dB**
terhadap bicubic, menang di seluruh patch pada ketiga seed. Rentang antar-seed
0,010 dB. Tabel lengkap + artefak: `results/exp_004/multi_seed.json` ·
`docs/hasil_multi_seed_20261126.md` · naskah §4.9.7. Pembanding masih satu seed.


## Cara menambah angka baru

1. Jalankan evaluasi dengan `--config configs/exp_004.yaml` (bukan `evaluate_final.py`
   — berkas itu masih memakai normalisasi hard-code `temp_max=100`).
2. Regenerasi analisis: `python backend/scripts/analisis_ee_bab4.py`.
3. Regenerasi gambar: `python backend/scripts/gambar_bab4_ee.py`.
4. Perbarui berkas ini **dan** `Obsidian/09_Results/ANGKA RESMI.md` sekaligus.

---

## Jangan dikutip sebagai hasil sekarang

| Angka | Asal | Status |
|---|---|---|
| 60,046 / 58,214 dB | dataset lama Landsat 9, QA_PIXEL, 24.593 patch | **arsip** — `docs/_ARSIP_ANGKA_RESMI_dataset_lama_20261031.md` |
| 57,78 / 59,77 dB (+1,99) | protokol DN-only, 2026-10-29 | **arsip** |
| 51,74 / 57,04 dB (+5,30) | protokol subsampling, Oktober 2026 | **arsip** |
| 55,565 dB | exp_002 (loss gabungan + Adam, lr 1×10⁻⁴, 43 epoch) | **superseded** oleh exp_004 |

exp_002 tetap boleh disebut di Bab IV sebagai perbandingan resep, tetapi angka resmi
yang dilaporkan adalah exp_004.
