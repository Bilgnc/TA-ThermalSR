# Perbandingan arsitektur pada dataset EE — 2026-11-18

Dataset: EE `EE_Downloads-20261117T080352Z-1-001` → patch 256×256 (LR 64×64, bicubic 4×).
Split spasial: **train Jawa Barat (1.232 patch) · val Jawa Tengah (324) · test Jawa Timur (904)**.
Normalisasi `[-10, 90] °C`, mask `250–345 K`, `data_range = 1.0`, metrik hanya piksel valid.
Model utama: exp_002 (`configs/exp_002.yaml`). Semua skrip: `backend/scripts/`.

## Hasil (split uji Jawa Timur, 904 patch, 404.671 piksel dimask)

| Arsitektur | Parameter | Epoch berjalan | PSNR (dB) | Δ vs bicubic | SSIM | MAE |
|---|---|---|---|---|---|---|
| **ResidualThermalSR** (utama) | 1.182.913 | 50 | **55,57** | **+1,50** | 0,9904 | 0,001695 |
| EDSR | 1.191.568 | 50 | 54,51 | +0,45 | 0,9896 | 0,001845 |
| VDSR | 665.921 | 17 (early stop) | 54,02 | −0,05 | 0,9871 | 0,002125 |
| *bicubic (baseline)* | — | — | *54,07* | *0* | *0,9871* | *0,002123* |
| ESPCN | 47.824 | 50 | 53,22 | −0,85 | 0,9878 | 0,002121 |
| *bilinear* | — | — | *52,67* | *−1,40* | *0,9836* | *0,002610* |
| *nearest* | — | — | *51,73* | *−2,34* | *0,9783* | *0,002876* |

Gambar: `results/perbandingan_arsitektur_ee.png`
JSON: `results/exp_002/eval_test.json` (utama), `eval_cmp50_edsr.json`, `eval_cmp_vdsr.json`,
`eval_cmp50_espcn.json`.

## Temuan

1. **Model residual (utama) menang jelas**: +1,50 dB di atas bicubic, dan +1,06 dB di atas EDSR.
   Arsitektur residual dengan head awal nol lebih mudah mempelajari *koreksi* terhadap bicubic
   daripada memprediksi citra HR dari nol.
2. **Jumlah epoch sangat menentukan untuk EDSR.** Pada 30 epoch EDSR hanya 52,09 dB
   (**−1,97 dB di bawah bicubic**); pada 50 epoch naik ke 54,51 dB (+0,45). Artinya perbandingan
   arsitektur pada dataset kecil ini **tidak sah** bila epoch-nya sedikit — kesimpulan bisa terbalik.
3. **ESPCN tetap di bawah bicubic** meski 50 epoch (53,22 dB). Dengan hanya 3 layer konvolusi dan
   47 ribu parameter, model ini tidak cukup kapasitas untuk data termal yang halus.
4. **VDSR berhenti di solusi identitas.** Model konvergen ke output ≈ bicubic (54,02 vs 54,07 dB),
   lalu early-stop pada epoch 17. Penyebab yang terbukti: zero-init layer terakhir memutus aliran
   gradien (lihat `docs/hasil_exp_002_exp_003_20261117.md`). Setelah zero-init dihapus model
   bergerak, tetapi tetap berhenti di sekitar baseline.
5. **Urutan akhir**: ResidualThermalSR > EDSR > bicubic ≈ VDSR > ESPCN > bilinear > nearest.

## Batasan yang harus disebut di laporan

- **Satu seed (42), satu split.** Belum ada estimasi varians; perbedaan kecil (< 0,5 dB) antar
  model tidak boleh diklaim signifikan tanpa pengulangan.
- **VDSR hanya 17 epoch** karena early stopping; bukan perlakuan yang setara dengan model lain.
  Alternatif yang sudah dicoba dan gagal memperbaiki: lr 1e-3, tanpa grad-clip.
- **Val = Jawa Tengah, test = Jawa Timur**; keduanya berbeda karakter dari Jawa Barat (train),
  sehingga angka val tidak bisa dipakai untuk memeringkat model di test.
- Dataset EE sendiri masih memiliki keterbatasan cakupan (lihat `docs/analisa_dataset_EE_20261117.md`).

## Reproduksi

> **Catatan (2026-11-25):** perintah di bawah adalah catatan historis percobaan
> 50 epoch. Config probe-nya (`cmp_ee50_*.yaml`) sudah dipindah ke
> `configs/_arsip/`. Konfigurasi pembanding yang angkanya dilaporkan di Bab IV
> adalah **`configs/cmp_ee4c_*.yaml`** (lr 1×10⁻⁴ + grad-clip 1,0) — lihat
> `docs/hasil_exp_004_20261118.md`.

```bash
# training (contoh EDSR; ulangi untuk espcn/vdsr)
.venv/Scripts/python.exe backend/scripts/train_comparison_models.py \
  --arch edsr --config configs/exp_002.yaml \
  --data-dir dataset/processed/ee_patches_256 \
  --epochs 50 --batch-size 8 \
  --out-dir outputs/checkpoints/cmp_ee50_edsr \
  --config-out configs/_arsip/cmp_ee50_edsr.yaml

# evaluasi (4 metode: nearest, bilinear, bicubic, model)
.venv/Scripts/python.exe backend/scripts/evaluate_ee_patches.py \
  --arch edsr --config configs/exp_002.yaml --split test \
  --ckpt outputs/checkpoints/cmp_ee50_edsr/best_model.pth \
  --out results/exp_002/eval_cmp50_edsr.json

# gambar perbandingan
.venv/Scripts/python.exe backend/scripts/make_arch_figure.py
```

Checkpoint: `outputs/checkpoints/{exp_002, cmp_ee50_edsr, cmp_ee_vdsr, cmp_ee50_espcn}/best_model.pth`.