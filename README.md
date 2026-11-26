# TA-ThermalSR — Super-Resolution Citra Termal Landsat

Kode penelitian Tugas Akhir: **super-resolution 4× band termal Landsat 8 `ST_B10`
menggunakan Residual CNN** (`ResidualThermalSR`) pada tiga kelompok kabupaten/kota
sampel di Pulau Jawa.

> **Tujuan repository ini.** Sebagai bahan verifikasi antara **script** dan
> **persamaan matematika** pada paper rujukan, sesuai arahan bimbingan
> (16 November 2026). Bagian [§4 Pemetaan persamaan → kode](#4-pemetaan-persamaan--kode)
> adalah inti dokumen ini.

| | |
|---|---|
| Peneliti | Bilal Hibatulloh — FTI Universitas Budi Luhur |
| Skema | Joint Undergraduate Thesis Supervision 2026/2027 (UBL × ITB) |
| Topik | Topic 1 — Thermal Image Super Resolution (CNN based model) |
| Pembimbing | [NAMA PEMBIMBING] |
| Data | Landsat 8 C2 L2 `ST_B10` (dataset bersama, 2020–2025) |
| Status | Eksperimen utama selesai; naskah dalam penyusunan |

---

## 1. Ringkasan hasil

Seluruh angka dihitung pada **904 patch uji** (Jawa Timur) yang tidak pernah dilihat
model, dengan degradasi sintetik bicubic 4×.

| Metode | Parameter | PSNR (dB) | SSIM | MAE (°C) | Δ vs bicubic |
|---|---:|---:|---:|---:|---:|
| Nearest | — | 51,730 | 0,9783 | 0,288 | −2,34 |
| Bilinear | — | 52,671 | 0,9836 | 0,261 | −1,40 |
| Bicubic | — | 54,067 | 0,9871 | 0,212 | 0,00 |
| ESPCN | 47.824 | 52,894 | 0,9874 | 0,215 | −1,17 |
| VDSR | 665.921 | 54,043 | 0,9871 | 0,212 | −0,02 |
| EDSR | 1.191.568 | 54,285 | 0,9895 | 0,183 | +0,22 |
| **ResidualThermalSR** | **1.182.913** | **55,579** | **0,9904** | **0,169** | **+1,51** |

- Model utama menang pada **904/904 patch** (Wilcoxon berpasangan, r_rb = 1,000).
- MAE turun **20,6%** (0,212 → 0,169 °C).
- Resep pelatihan seragam (arahan pembimbing): **L1 + AdamW + lr 5×10⁻⁴**.
- Pelatihan 8 menit pada RTX 2060 12 GB, puncak VRAM 0,94 GB.

Angka mentah: [`results/exp_004/analisis_bab4.json`](results/exp_004/analisis_bab4.json)
dan [`results/exp_004/eval_test.json`](results/exp_004/eval_test.json).

---

## 2. Struktur repository

```
.
├── backend/
│   ├── src/
│   │   ├── data/          # Landsat, ERA5, preprocessing, masking, cached dataset
│   │   ├── models/        # ResidualThermalSR + pembanding (ESPCN, VDSR, EDSR)
│   │   ├── training/      # Trainer, masked loss, optimizer
│   │   ├── evaluation/    # PSNR, SSIM, MAE, RMSE, R² (mask-aware)
│   │   └── inference/     # Inferencer
│   └── scripts/           # 45 skrip — indeks: backend/scripts/README.md
├── configs/               # 7 aktif: exp_001…004 + cmp_ee4c_{edsr,espcn,vdsr}
├── tests/                 # 38 berkas unit test, 348 tes
├── frontend/              # Purwarupa Streamlit
├── docs/
│   ├── paper/             # Naskah TA lengkap (Bab I–V)
│   ├── gambar/            # Gambar Bab III–IV
│   ├── ANGKA_RESMI.md     # Sumber tunggal angka resmi
│   ├── decision_log.md    # Catatan keputusan (DEC-001…DEC-026)
│   └── hasil_exp_*.md     # Laporan tiap eksperimen
├── results/exp_*/         # Metrik JSON resmi + metrik per patch
└── dataset/splits/        # Daftar patch per split (reproduksibilitas)
```

---

## 3. Data dan praproses

**Sumber.** Dataset bersama dari pembimbing: Landsat 8 Collection 2 Level-2
(`LANDSAT/LC08/C02/T1_L2`) via Google Earth Engine — 15 scene, 3 kelompok
kabupaten × 5 tanggal (2020–2025), berisi `ST_B10` (LST) dan NDVI.

**Konversi suhu.**

```
T(K)  = DN × 0,00341802 + 149,0
T(°C) = T(K) − 273,15
```

**Masking.** Dataset tidak menyertakan band `QA_PIXEL`, sehingga mask dibangun dari
kriteria fisik, bukan deteksi awan:

```
valid = isfinite(LST) ∧ 250 K ≤ LST ≤ 345 K ∧ isfinite(NDVI)
```

Patch hanya diterima bila **≥ 90%** pikselnya valid. Konsekuensi: **klaim
"bebas awan" tidak dibuat** pada penelitian ini.

**Normalisasi.** `x' = (T − (−10)) / (90 − (−10))`, `data_range = 1,0`.

**Pembentukan pasangan.** HR 256×256 → LR 64×64 dengan bicubic + anti-aliasing
(`skimage.transform.resize`, `order=3`).

**Split spasial per provinsi** (bukan acak — satu lokasi muncul di 5 tanggal dengan
tumpang tindih 87–98%):

| Split | Provinsi | Patch |
|---|---|---:|
| train | Jawa Barat | 1.232 |
| val | Jawa Tengah | 324 |
| test | Jawa Timur | **904** |

Daftar patch per split: `dataset/splits/ee_256_split.json`.

---

## 4. Pemetaan persamaan → kode

Tabel ini yang perlu diperiksa terhadap paper rujukan. Nomor baris merujuk pada
commit terbaru di repository ini.

| # | Persamaan / konsep | Rujukan | Implementasi | Berkas:baris |
|---|---|---|---|---|
| 1 | Konversi DN → LST | USGS C2 L2 | `landsat_dn_to_celsius` | `backend/src/data/preprocessing.py:20` |
| 2 | Model degradasi `y = D(x; k, s)` | [Dong 2016] | `make_lr(hr, scale=4, mode="bicubic")` | `backend/src/data/preprocessing.py:156` |
| 3 | Normalisasi rentang | — | `(x − temp_min) / (temp_max − temp_min)` | `backend/src/data/cached_dataset.py:107–108` |
| 4 | Loss L1 bermask | [Lim 2017] | `_MaskedL1.forward` | `backend/src/training/trainer.py:57` |
| 5 | AdamW (weight decay terpisah) | [Loshchilov 2019] | `if _opt == "adamw"` | `backend/src/training/trainer.py:222` |
| 6 | Residual block `H(x)=ReLU(F(x)+x)` | [He 2016], [Lim 2017] | `ResidualBlock.forward` | `backend/src/models/residual_thermal_sr.py:47–50` |
| 7 | Inisialisasi He/Kaiming | [He 2015] | `nn.init.kaiming_normal_` | `backend/src/models/residual_thermal_sr.py:41–44` |
| 8 | Sub-pixel convolution | [Shi 2016] | `nn.PixelShuffle(upscale_factor)` | `backend/src/models/residual_thermal_sr.py:89–93` |
| 9 | Kepala residual nol → identitas bicubic | [Kim 2016] | `nn.init.zeros_(self.residual_head.weight)` | `backend/src/models/residual_thermal_sr.py:100–101` |
| 10 | **Koreksi terbatas** `α·tanh(F)` | — | `residual = self.residual_scale * torch.tanh(raw)` | `backend/src/models/residual_thermal_sr.py:127` |
| 11 | `H = clamp(Bicubic↑(y) + residual)` | — | `out = base + residual`; `clamp(0,1)` | `backend/src/models/residual_thermal_sr.py:129–138` |
| 12 | PSNR `10·log₁₀(1/MSE)` | — | `calculate_metrics` | `backend/src/evaluation/evaluator.py:8` |
| 13 | SSIM, MAE, RMSE, R² | [Wang 2004] | `calculate_metrics` | `backend/src/evaluation/evaluator.py:8` |
| 14 | Uji Wilcoxon + rank-biserial | [Wilcoxon 1945] | `wilcoxon_p` | `backend/scripts/analisis_ee_bab4.py` |

### 4.1 Persamaan lengkap model

```
F  = Blocks( ReLU( Head(y) ) )                    # 8 residual block, 64 kanal
Z  = PixelShuffle₄( Conv3×3( F ) )                # 64 kanal @64×64 → 64 kanal @256×256
c  = Conv3×3_θ₀( Z )                              # θ₀ = 0  (zero-init)
H  = clamp( Bicubic↑₄(y) + α · tanh(c), 0, 1 )    # α = 0,06
```

**Mengapa ada `α · tanh`?** Koreksi dibatasi ±0,06 pada skala normalisasi 100 °C,
yaitu **±6 °C per piksel**. Tujuannya mencegah model menghasilkan lonjakan suhu yang
tidak fisik pada citra termal. Konsekuensinya: keunggulan nominal model kecil dan
model tidak dapat memperbaiki galat besar — dan inilah sebabnya model tidak pernah
memperburuk hasil interpolasi pada data ini.

### 4.2 Rincian arsitektur (jumlah parameter terverifikasi)

| Komponen | Konfigurasi | Parameter |
|---|---|---:|
| Head | `Conv2d(1 → 64, 3×3)` | 640 |
| Residual block × 8 | `Conv(64→64) × 2` per blok | 590.848 |
| Rekonstruksi | `Conv2d(64 → 1024, 3×3)` | 590.848 |
| Kepala residual | `Conv2d(64 → 1, 3×3)` | 577 |
| **Total** | | **1.182.913** |

---

## 5. Cara mereproduksi

### 5.1 Instalasi

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install -r requirements.txt
```

### 5.2 Purwarupa GUI (demo)

```bash
start.bat            # menu Tkinter → tombol "Buka GUI Resmi"
# atau langsung:
start_hasil.bat      # Streamlit di http://localhost:8502
```

GUI resmi adalah **`frontend/app_hasil_ee.py`** (dataset EE, model `exp_004`).
`frontend/app.py` adalah GUI lama (dataset Landsat 9) yang **dipertahankan sebagai
LEGACY** dan menampilkan banner peringatan saat dibuka — jangan dipakai untuk angka
Bab IV.

### 5.3 Siapkan data

Letakkan dataset bersama pada `EE_Downloads-20261117T080352Z-1-001/EE_Downloads/`,
lalu bentuk patch:

```bash
python backend/scripts/preprocess_ee_patches.py \
  --patch-size 256 --stride 128 --min-valid 0.9 --save-ndvi
```

### 5.4 Latih model utama (resep pembimbing)

```bash
python backend/scripts/train_exp_001.py \
  --config configs/exp_004.yaml \
  --data-dir dataset/processed/ee_patches_256
```

### 5.5 Latih model pembanding

```bash
for a in espcn vdsr edsr; do
  python backend/scripts/train_comparison_models.py \
    --arch $a --config configs/exp_004.yaml \
    --data-dir dataset/processed/ee_patches_256 \
    --epochs 50 --batch-size 8 --loss l1 --optimizer adamw \
    --weight-decay 1e-4 --lr 1e-4 --grad-clip 1.0 \
    --out-dir outputs/checkpoints/cmp_ee4c_$a
done
```

> Model pembanding memakai lr 1×10⁻⁴ + gradient clipping 1,0 karena pada 5×10⁻⁴
> tanpa clipping EDSR divergen. Pengecualian ini dinyatakan terbuka di Bab III.

### 5.6 Evaluasi dan analisis

```bash
python backend/scripts/evaluate_ee_patches.py \
  --config configs/exp_004.yaml --split test \
  --ckpt outputs/checkpoints/exp_004/best_model.pth \
  --out results/exp_004/eval_test.json

python backend/scripts/analisis_ee_bab4.py   # → results/exp_004/analisis_bab4.json
python backend/scripts/gambar_bab4_ee.py     # → gambar Bab IV
```

### 5.7 Tes

```bash
pytest -q
```

CI menjalankan seluruh suite pada setiap push ke `main` (`.github/workflows/ci.yml`,
ubuntu-latest, Python 3.12): <https://github.com/Bilgnc/TA-ThermalSR/actions/workflows/ci.yml>

Hasil yang diharapkan pada salinan bersih (tanpa dataset, checkpoint, dan vault):
**313 passed, 35 skipped, 0 failed** (total 348). Tes yang memerlukan artefak di-`.gitignore`
(dataset mentah, checkpoint, `demo_bundle/`, vault Obsidian) otomatis **skip**, bukan
gagal — jadi bila muncul kegagalan, itu benar-benar masalah kode, bukan artefak yang
hilang.

Pada mesin yang lengkap (punya dataset dan checkpoint) hasilnya **348 passed**.

CI (Linux, CPU) menghasilkan **300 passed, 36 skipped**; selisih satu tes adalah uji CUDA
yang berjalan di mesin ber-GPU.

---

## 6. Hyperparameter

| Parameter | Utama | Pembanding |
|---|---|---|
| Loss | L1 (mask-aware) | L1 |
| Optimizer | AdamW | AdamW |
| Weight decay | 1×10⁻⁴ | 1×10⁻⁴ |
| Learning rate | **5×10⁻⁴** | 1×10⁻⁴ |
| Gradient clipping | — | 1,0 |
| Batch size | 8 | 8 |
| Epoch maks | 50 | 50 |
| Scheduler | ReduceLROnPlateau (0,5; patience 5) | idem |
| Early stopping | patience 10 | idem |
| Seed | 42 | 42 |

---

## 7. Catatan dan keterbatasan

1. **Dataset tidak menyertakan `QA_PIXEL`** → masking berbasis rentang suhu fisik,
   bukan deteksi awan. Klaim "bebas awan" tidak dibuat. Implementasi masking
   QA_PIXEL tetap ada di `backend/src/data/cloud_masking.py` dan akan diaktifkan
   bila band tersebut tersedia.
2. **NDVI tidak dipakai sebagai kanal masukan** — nilainya di luar [−1, 1] pada
   dataset ini (dihitung tanpa *clip*) dan resolusinya identik dengan target
   (kebocoran informasi).
3. **Cakupan wilayah tidak merata**: Jawa Barat 87–99%, Jawa Tengah 10–13%,
   Jawa Timur 28–87% (batas orbit path/row, bukan awan).
4. **Degradasi sintetik** — klaim dibatasi pada *reduced-resolution reconstruction*,
   bukan peningkatan resolusi fisik sensor TIRS (±100 m).
5. **Satu seed**, satu musim (Juli–September). Selisih < ±0,5 dB belum layak disebut
   signifikan antar resep.

---

## 8. Rujukan utama

| Kode | Paper |
|---|---|
| [Dong 2016] | Dong dkk., *Image Super-Resolution Using Deep Convolutional Networks*, TPAMI 2016 |
| [Kim 2016] | Kim dkk., *Accurate Image Super-Resolution Using Very Deep Convolutional Networks*, CVPR 2016 |
| [Shi 2016] | Shi dkk., *Real-Time Single Image and Video SR Using an Efficient Sub-Pixel CNN*, CVPR 2016 |
| [Lim 2017] | Lim dkk., *Enhanced Deep Residual Networks for Single Image SR*, CVPRW 2017 |
| [He 2016] | He dkk., *Deep Residual Learning for Image Recognition*, CVPR 2016 |
| [Loshchilov 2019] | Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 |
| [Wang 2004] | Wang dkk., *Image Quality Assessment: From Error Visibility to SSIM*, IEEE TIP 2004 |

Daftar pustaka lengkap (23 rujukan, ber-DOI): `docs/paper/Laporan-TA-Lengkap.md`.

---

## 9. Akses dan lisensi

Repository ini **privat**. Akses diberikan hanya kepada pemilik dan pembimbing yang
ditambahkan sebagai *collaborator*. Kode disediakan untuk keperluan akademik dan
verifikasi kesesuaian implementasi dengan persamaan pada paper rujukan.
Dataset Landsat 8 Collection 2 Level-2 bersifat terbuka (USGS *public domain*).

Untuk pembimbing: setelah menerima undangan collaborator, mulai dari
[§4 Pemetaan persamaan → kode](#4-pemetaan-persamaan--kode), lalu periksa berkas
`backend/src/models/residual_thermal_sr.py` (arsitektur) dan
`backend/src/training/trainer.py` (loss dan optimizer). Angka hasil tersimpan pada
`results/exp_004/analisis_bab4.json`.
