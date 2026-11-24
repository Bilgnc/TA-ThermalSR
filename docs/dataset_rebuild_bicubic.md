# Rebuild Dataset dengan Degradasi Bicubic (persetujuan 2026-10-28)

> **DOKUMEN HISTORIS — pra-dataset EE.**
> Angka yang berlaku sekarang: **PSNR 55,579 dB vs bicubic 54,067 dB (+1,513)**
> pada 904 patch uji, dataset EE (exp_004) — lihat `docs/ANGKA_RESMI.md`.
> Angka 59,77 / 57,78 dB di dokumen ini berasal dari protokol 2026-10-29 dan hanya
> berlaku sebagai catatan sejarah, bukan hasil yang dilaporkan.


Dokumen ini mencatat **temuan audit** dan **prosedur rebuild** setelah ditemukan bahwa
dataset yang dipakai sampai 2026-10-27 dibangun dengan **subsampling** `hr[::4, ::4]`,
bukan bicubic seperti yang tertulis pada Bab I/diagram pipeline.

## 1. Bukti temuan (bukan dugaan)

| Pemeriksaan | Hasil |
|---|---|
| Bandingkan patch LR di disk dengan `hr[::4, ::4]` | **identik** (selisih maksimum 0.0) pada 3 patch validasi |
| Bandingkan dengan bicubic (`resize(order=3, anti_aliasing=True)`) | **berbeda** (selisih maksimum 0.23–26.29 °C) |
| Bentuk berkas | HR 96×96, LR 24×24 (keduanya benar) |
| Dataset yang dipakai pelatihan & evaluasi | `CachedThermalSRDataset` membaca `patches/{split}/lr/*.npy` |
| Skrip pembangun dataset | `preprocess_java_patches.py` menulis `lr = hr_filled[::4, ::4]` |

Kesimpulan: model dilatih dan dievaluasi pada LR hasil **point sampling 4×**, bukan
penurunan skala bicubic. Perbandingan antar-model tetap adil (semua menerima LR yang sama),
tetapi klaim metodologi "bicubic downsample 4×" **tidak benar** untuk dataset lama, dan tugas
subsampling lebih mudah daripada bicubic (tanpa blur anti-alias).

Ditemukan juga dua implementasi degradasi lain yang tidak dipakai: `java_dataset.py` (order=3)
dan `make_lr` GUI (default bilinear). Sejak 2026-10-28 semuanya disatukan.

## 2. Keputusan

**Opsi B dipilih (2026-10-28):** bangun ulang dataset dengan degradasi **bicubic 4×**
(`order=3`, `anti_aliasing=True`) lalu **latih ulang** model utama + EDSR + ESPCN di server
kampus Linux. Angka laporan akan berubah; seluruh angka lama (PSNR 57,04 dB dkk.) **tidak boleh
dikutip lagi** setelah rebuild selesai.

## 3. Satu sumber kebenaran degradasi

`backend/src/data/preprocessing.py`:

```python
def make_lr(hr, scale=4, mode="bicubic", valid_mask=None):
    """mode="bicubic" (kanonik) atau "subsample" (protokol lama, arsip)."""
```

- `mode="bicubic"` → `skimage.transform.resize(..., order=3, anti_aliasing=True)`.
- Piksel tidak valid **diisi rata-rata piksel valid patch itu** sebelum resize, supaya nilai 0
  di area awan tidak menyebar ke piksel sah oleh kernel bicubic. Nilai isian ini tidak pernah
  dinilai (loss/metrik memakai mask).
- GUI (`frontend/app.py:make_lr`), preprocessing, dan `degrade_image` kini memakai fungsi ini.

## 4. Prosedur di server kampus (Linux)

```bash
cd ~/Anthel
source .venv/bin/activate          # atau scripts/linux/setup_env.sh

# 1) Bangun dataset BARU (tidak menimpa yang lama)
TA_LR_MODE=bicubic \
TA_OUTPUT_DIR=dataset/processed/patches_bicubic \
python backend/scripts/preprocess_java_patches.py

# 2) Latih ulang model utama
python backend/scripts/train_exp_001.py \
    --config configs/exp_001.yaml \
    --patches dataset/processed/patches_bicubic \
    --checkpoint-dir outputs/checkpoints_bicubic \
    --allow-overwrite

# 3) Latih ulang pembanding (satu per satu; VRAM 12 GB di PC, lebih ketat kalau di server)
python backend/scripts/train_comparison_models.py --model edsr  \
    --patches dataset/processed/patches_bicubic \
    --checkpoint-dir outputs/checkpoints_bicubic/edsr  --allow-overwrite
python backend/scripts/train_comparison_models.py --model espcn \
    --patches dataset/processed/patches_bicubic \
    --checkpoint-dir outputs/checkpoints_bicubic/espcn --allow-overwrite

# 4) Evaluasi resmi + uji berpasangan (26.256 patch)
python backend/scripts/evaluate_final.py --patches dataset/processed/patches_bicubic \
    --ckpt outputs/checkpoints_bicubic/best_model.pth --split val
python backend/scripts/paired_comparison.py --patches dataset/processed/patches_bicubic --split val
```

Sebelum menjalankan: `python backend/scripts/check_env.py` harus melaporkan READY, dan
`dataset/processed/patches_bicubic` belum ada (kalau ada, pakai `--allow-overwrite` dengan sadar).

## 5. Uji cepat sebelum meninggalkan server

```bash
# 1 scene saja, ±2-4 menit, untuk memastikan protokol & I/O benar
TA_LR_MODE=bicubic TA_MAX_SCENES=1 \
TA_OUTPUT_DIR=/tmp/patches_smoke \
python backend/scripts/preprocess_java_patches.py

# verifikasi patch LR = bicubic dari HR (bukan subsampling)
python - <<'PY'
import numpy as np, glob, os
from skimage.transform import resize
hp = sorted(glob.glob('/tmp/patches_smoke/train/hr/*.npy'))[0]
hr = np.load(hp); lr = np.load(hp.replace('/hr/','/lr/'))
bic = resize(hr, (lr.shape[0], lr.shape[1]), order=3, anti_aliasing=True, preserve_range=True)
print('LR == bicubic ?', np.allclose(lr, bic, atol=1e-5))
print('LR == subsample ?', np.allclose(lr, hr[::4, ::4]))
PY
```

## 6. Setelah rebuild selesai (checklist)

1. Salin `results/metrics/*_val_full.json` yang baru ke laptop; **hapus/tandai** yang lama
   (mis. pindah ke `results/metrics/_arsip_subsample/`).
2. Perbarui angka di: Bab I (abstrak + §1.1(e)), Bab IV, `Perbandingan Model Bab IV.md`,
   G1–G7 (caption), laporan progres, dan paket demo (`demo_prep.py`).
3. Perbarui `configs/exp_001.yaml` (sudah `loss: composite`? lihat catatan) dan teks
   "degradasi" di tab Tentang GUI (kini: bicubic 4×).
4. Jalankan ulang uji: `pytest -q` (kini 270+ tes) dan `python backend/scripts/check_env.py`.
5. Perbarui paket demo laptop (`make_demo_package.py --zip`) agar aset memakai model baru.

## 7. Yang TIDAK berubah

Protokol evaluasi (PSNR/SSIM/MAE dengan `valid_mask`, `data_range=1.0`), split
train 2023 / val 2024, jumlah patch (kecuali patch yang ditolak karena ambang valid),
arsitektur model, loss komposit bermask, dan aturan "piksel awan tidak dihitung".

Terkait: [[Cloud Masking QA_PIXEL]] · [[Audit Bug & Fitur - 2026-10-18]] · `docs/dataset_rebuild_bicubic.md`