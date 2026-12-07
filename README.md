# TA-ThermalSR — Super-Resolution Citra Termal Landsat

Kode penelitian Tugas Akhir: **super-resolution 4× band termal Landsat 8 `ST_B10`
menggunakan Residual CNN** (`ResidualThermalSR`) pada tiga kelompok kabupaten/kota
sampel di Pulau Jawa.

**Repository ini berisi program, bukan laporan.** Naskah TA (Bab I–V) tidak disertakan
di sini; yang ada adalah kode, konfigurasi, bobot model, angka hasil, dan dokumen teknis
yang menjelaskan mengapa setiap keputusan diambil.

> **Tujuan repository ini.** Bahan verifikasi antara **script** dan **persamaan
> matematika** pada paper rujukan, sesuai arahan bimbingan 16 November 2026.
> Inti pemeriksaan ada di [§5 Pemetaan persamaan → kode](#5-pemetaan-persamaan--kode).

> [!IMPORTANT]
> ### Keterbatasan dataset — baca sebelum menafsirkan angka
>
> Dataset dari pembimbing **bukan mosaik Pulau Jawa**. Setiap berkas hanya irisan
> **satu scene** Landsat, sehingga:
>
> | Keterbatasan | Akibat |
> |---|---|
> | Cakupan hanya sebagian area sampel | **peta suhu seluruh Pulau Jawa tidak dapat dibuat**; GUI hanya menampilkan hasil per ubin |
> | Cakupan tidak merata | Jawa Barat 87–99 %, Jawa Tengah **10–13 %**, Jawa Timur 28–87 % |
> | Tidak ada band `QA_PIXEL` | mask memakai rentang fisik 250–345 K, bukan deteksi awan → **klaim "bebas awan" tidak dibuat** |
>
> Tiga hal lain: **NDVI rusak** (di luar [−1, 1], tidak dipakai sebagai masukan) ·
> **LST mengandung nilai tak fisis** (244–356 K) · **satu musim saja** (Juli–September).
>
> Rincian + bukti: [§4 Dataset](#4-dataset-isi-hasil-dan-keterbatasan) dan
> [`docs/DATASET.md`](docs/DATASET.md). Keterbatasan metodologis: [§9](#9-catatan-dan-keterbatasan).

---

## 1. Mulai cepat — verifikasi dalam 3 menit

Tidak perlu dataset (1,5 GB), tidak perlu melatih ulang. Repository ini sudah memuat
**4 checkpoint** (37 MB) dan **subset 30 patch uji** (10 MB) khusus untuk pemeriksaan.

```bash
git clone <url-repo>  &&  cd TA-ThermalSR
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements.txt

python scripts/verifikasi_cepat.py        # model utama, ±5 detik
python scripts/verifikasi_cepat.py --semua  # bandingkan 4 model
pytest -q                                  # 352 tes
```

Keluaran yang diharapkan (subset 30 patch, CPU atau GPU):

```
  utama (ResidualThermalSR)
    checkpoint : epoch 19 · 1,182,913 parameter
    PSNR       : 59.286 dB  (bicubic 57.905 dB)
    selisih    : +1.382 dB   <- harus POSITIF
    menang     : 30/30 patch (100.0 %)
  KESIMPULAN: model LEBIH BAIK dari bicubic
  STATUS    : LULUS
```

> Angka pada subset 30 patch **bukan** angka resmi. Angka resmi dihitung pada
> **904 patch** (PSNR 55,579 vs 54,067 dB). Selisih wajar karena komposisi patch
> berbeda; yang diperiksa di sini adalah **arah dan besaran efek**, bukan digitnya.
> Rincian: [`dataset/uji_verifikasi/README.md`](dataset/uji_verifikasi/README.md).

Membuka purwarupa GUI:

```bash
start.bat            # menu → tombol "Buka GUI Resmi"
start_hasil.bat      # atau langsung: Streamlit di http://localhost:8502
```

GUI resmi adalah **`frontend/app_hasil_ee.py`** (dataset EE, model `exp_004`).
`frontend/app.py` adalah GUI lama (dataset Landsat 9) yang dipertahankan sebagai
**LEGACY** dan menampilkan banner peringatan — jangan dipakai untuk angka Bab IV.

---

## 2. Status

| | |
|---|---|
| Peneliti | Bilal Hibatulloh — FTI Universitas Budi Luhur |
| Skema | Joint Undergraduate Thesis Supervision 2026/2027 (UBL × ITB) |
| Topik | Topic 1 — Thermal Image Super Resolution (CNN based model) |
| Pembimbing | [NAMA PEMBIMBING] |
| Data | Landsat 8 C2 L2 `ST_B10` (dataset bersama pembimbing, 2020–2025) |
| Eksperimen | **selesai** — model utama + 3 pembanding + 3 seed |
| Naskah | draf lengkap sudah dikirim ke pembimbing untuk diperiksa |
| Tes | 352 lulus · CI hijau |
| **Keterbatasan utama** | **tidak dapat membuat peta mosaik seluruh Pulau Jawa** · tanpa band `QA_PIXEL` · NDVI tidak dipakai · satu musim → [rincian](#4-dataset-isi-hasil-dan-keterbatasan) |

---

## 3. Ringkasan hasil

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

- Model utama menang pada **904/904 patch** (Wilcoxon berpasangan, r_rb = 1,000,
  p = 1,5×10⁻¹⁴⁹). Selisih positif di **5/5 tanggal uji**.
- MAE turun **20,6 %** (0,212 → 0,169 °C).
- Diulang pada **3 seed**: **55,583 ± 0,006 dB** (selisih +1,516 ± 0,006 dB), menang
  di seluruh patch pada ketiga seed → keunggulan tidak bergantung pada satu undian
  inisialisasi. Lihat [`docs/hasil_multi_seed_20261126.md`](docs/hasil_multi_seed_20261126.md).
- Resep pelatihan seragam (arahan pembimbing): **L1 + AdamW + lr 5×10⁻⁴**.
- Pelatihan 8 menit pada RTX 2060 12 GB, puncak VRAM 0,94 GB.

Angka mentah: [`results/exp_004/analisis_bab4.json`](results/exp_004/analisis_bab4.json) ·
[`results/exp_004/eval_test.json`](results/exp_004/eval_test.json) ·
[`results/exp_004/multi_seed.json`](results/exp_004/multi_seed.json) ·
tabel CSV [`results/exp_004/tabel_4_*.csv`](results/exp_004/).

> [!WARNING]
> **Angka di atas berlaku untuk 904 patch pada tiga klaster kabupaten sampel — bukan
> untuk seluruh Pulau Jawa.** Dataset tidak dapat menghasilkan peta mosaik Jawa
> (lihat keterbatasan di bagian atas dokumen ini). Model juga tidak menciptakan
> informasi termal di bawah ±100 m, karena kanal termal TIRS beresolusi *native* ±100 m;
> yang dipertajam adalah representasi spasial pada grid 30 m.

---

## 4. Dataset: isi, hasil, dan keterbatasan

Ringkasan di bawah; rincian lengkap di **[`docs/DATASET.md`](docs/DATASET.md)**.

**Yang diberikan (16 Nov 2026):** 32 berkas ± 931 MB — 15 scene Landsat 8 C2 L2
(band 1 = NDVI, band 2 = LST Kelvin), 15 berkas ERA5-Land, 1 poligon area sampel
(`Study Area.gpkg`), dan notebook GEE yang mengekspornya. Tersusun dari **3 kelompok
kabupaten × 5 tanggal musim kemarau 2020–2025**.

**Yang dapat dihasilkan:** **2.460 pasangan patch** 256×256 → 64×64, dibagi spasial
per provinsi (1.232 latih / 324 validasi / 904 uji).

### Keterbatasan yang membatasi klaim

| # | Keterbatasan | Akibat |
|---|---|---|
| 1 | **Bukan mosaik** — notebook memakai `landsat_collection.first()` lalu mengekspor ke bbox poligon, sehingga tiap berkas hanya irisan **satu scene** WRS | **peta suhu seluruh Pulau Jawa tidak dapat dibuat**; GUI hanya menampilkan hasil per ubin pada area sampel |
| 2 | Cakupan tidak merata | Jawa Barat 87–99 %, Jawa Tengah **10–13 %**, Jawa Timur 28–87 % |
| 3 | **Tidak ada `QA_PIXEL` / `ST_QA`** | mask memakai rentang fisik 250–345 K, bukan deteksi awan → **klaim "bebas awan" tidak dibuat** |
| 4 | **NDVI rusak** (2,6–27 % piksel di luar [−1, 1], ekstrem −5.830 / +7.579) | NDVI **tidak** dipakai sebagai kanal masukan; tidak dapat diperbaiki tanpa `SR_B4`/`SR_B5` mentah |
| 5 | LST mengandung nilai tak fisis (244–356 K; −29 °C … +83 °C) | masking wajib, bukan opsional |
| 6 | Grid tidak habis dibagi 256/4 | perlu padding sebelum pemotongan patch |
| 7 | Satu musim (Juli–September) | generalisasi ke musim hujan tidak dapat diklaim |

**Ekspor ulang (v2) sudah disusun tetapi ditunda** atas keputusan penulis (DEC-027),
karena fokus berpindah ke penyelesaian naskah. Daftar perbaikan yang diperlukan ada di
[`docs/DATASET.md` §5](docs/DATASET.md).

---

## 5. Pemetaan persamaan → kode

Tabel ini yang perlu diperiksa terhadap paper rujukan. Nomor baris merujuk pada commit
terbaru di repository ini.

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

### 5.1 Persamaan lengkap model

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

### 5.2 Rincian arsitektur (jumlah parameter terverifikasi)

| Komponen | Konfigurasi | Parameter |
|---|---|---:|
| Head | `Conv2d(1 → 64, 3×3)` | 640 |
| Residual block × 8 | `Conv(64→64) × 2` per blok | 590.848 |
| Rekonstruksi | `Conv2d(64 → 1024, 3×3)` | 590.848 |
| Kepala residual | `Conv2d(64 → 1, 3×3)` | 577 |
| **Total** | | **1.182.913** |

---

## 6. Struktur repository

```
.
├── backend/
│   ├── src/
│   │   ├── data/          # Landsat, ERA5, preprocessing, masking, cached dataset
│   │   ├── models/        # ResidualThermalSR + pembanding (ESPCN, VDSR, EDSR)
│   │   ├── training/      # Trainer, masked loss, optimizer
│   │   ├── evaluation/    # PSNR, SSIM, MAE, RMSE, R² (mask-aware)
│   │   └── inference/     # Inferencer
│   └── scripts/           # 47 skrip — indeks: backend/scripts/README.md
├── configs/               # aktif: exp_002…004 + cmp_ee4c_{edsr,espcn,vdsr}
├── tests/                 # 38 berkas, 352 tes (CI: GitHub Actions)
├── frontend/              # Purwarupa Streamlit (app_hasil_ee.py = resmi)
├── scripts/
│   ├── verifikasi_cepat.py   # pemeriksaan 30 patch, ±5 detik
│   └── reproduce.sh          # rantai penuh: praproses → latih → evaluasi → analisis
├── dataset/
│   ├── uji_verifikasi/    # 30 patch subset (untuk menjalankan repo tanpa data 1,5 GB)
│   └── splits/            # ee_256_split.json — definisi split resmi
├── outputs/checkpoints/   # 4 checkpoint yang disertakan (37 MB)
├── results/exp_004/       # angka resmi: JSON, NPZ per patch, tabel CSV
└── docs/
    ├── DATASET.md         # isi dataset, hasil, dan keterbatasannya
    ├── ANGKA_RESMI.md     # sumber tunggal angka resmi
    ├── decision_log.md    # 28 keputusan (DEC-001…DEC-028) + indeks
    ├── hasil_*.md         # laporan tiap eksperimen
    └── gambar/            # gambar Bab III–IV
```

Repository ini **tidak** memuat: dataset mentah/patch (1,5 GB), naskah TA, notebook,
dan paket demo laptop. Semuanya disimpan terpisah.

---

## 7. Cara mereproduksi

Rantai lengkap dalam satu perintah (butuh dataset; lewati bila hanya memeriksa):

```bash
bash scripts/reproduce.sh --dari-evaluasi   # evaluasi → analisis → CSV → cek angka
bash scripts/reproduce.sh --cek             # hanya periksa artefak ada
bash scripts/reproduce.sh                   # dari awal: praproses → latih → evaluasi
```

Langkah manual:

**7.1 Instalasi**

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install -r requirements.txt
```

**7.2 Siapkan data**

Letakkan dataset bersama pada `EE_Downloads-20261117T080352Z-1-001/EE_Downloads/`,
lalu bentuk patch:

```bash
python backend/scripts/preprocess_ee_patches.py \
  --patch-size 256 --stride 128 --min-valid 0.9 --save-ndvi
```

**7.3 Latih model utama (resep pembimbing)**

```bash
python backend/scripts/train_exp_001.py \
  --config configs/exp_004.yaml \
  --data-dir dataset/processed/ee_patches_256
```

**7.4 Latih model pembanding**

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
> tanpa clipping EDSR divergen. Pengecualian ini dinyatakan terbuka.

**7.5 Evaluasi, analisis, dan pengulangan seed**

```bash
python backend/scripts/evaluate_ee_patches.py \
  --config configs/exp_004.yaml --split test \
  --ckpt outputs/checkpoints/exp_004/best_model.pth \
  --out results/exp_004/eval_test.json

python backend/scripts/analisis_ee_bab4.py   # → analisis_bab4.json
python backend/scripts/ekspor_tabel_csv.py   # → tabel_4_*.csv

# pengulangan seed (--checkpoint-dir WAJIB terpisah agar hasil resmi tidak tertimpa)
python backend/scripts/train_exp_001.py --config configs/exp_004.yaml \
  --data-dir dataset/processed/ee_patches_256 --seed 43 \
  --checkpoint-dir outputs/checkpoints/exp_004_s43
python backend/scripts/analisis_multi_seed.py
```

**7.6 Tes**

```bash
pytest -q
```

CI menjalankan suite yang sama pada setiap push ke `main`
(`.github/workflows/ci.yml`, ubuntu-latest, Python 3.12):
<https://github.com/Bilgnc/TA-ThermalSR/actions/workflows/ci.yml>

| Lingkungan | Hasil |
|---|---|
| Mesin lengkap (dataset + checkpoint + vault) | **352 passed** |
| Salinan repo ini (tanpa dataset mentah/vault) | **± 313 passed, ± 35 skipped** |
| CI (Linux, CPU) | **± 312 passed, ± 36 skipped** |

Tes yang butuh artefak di-`.gitignore` otomatis **skip**, bukan gagal — jadi bila
muncul kegagalan, itu benar-benar masalah kode. Selisih jumlah skip antar-lingkungan
wajar: repo ini sudah memuat checkpoint dan subset patch, mesin lokal mungkin juga
punya dataset penuh.

---

## 8. Hyperparameter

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
| Seed | 42 (utama) + 43, 44 (pengulangan) | 42 |
| Patch HR → LR | 256 → 64 (faktor 4) | idem |

---

## 9. Catatan dan keterbatasan

1. **Dataset bukan mosaik** → peta suhu seluruh Pulau Jawa tidak dapat dibuat; cakupan
   area sah 10–99 % tergantung provinsi. Rincian: [`docs/DATASET.md`](docs/DATASET.md).
2. **Tidak ada `QA_PIXEL`** → masking berbasis rentang suhu fisik 250–345 K, bukan
   deteksi awan. Klaim "bebas awan" tidak dibuat. Implementasi masking QA_PIXEL tetap
   ada di `backend/src/data/cloud_masking.py` dan siap dipakai bila band tersedia.
3. **NDVI tidak dipakai sebagai kanal masukan** — nilainya di luar [−1, 1] pada dataset
   ini (dihitung tanpa *clip*) dan resolusinya identik dengan target (kebocoran informasi).
4. **Degradasi sintetik** — klaim dibatasi pada *reduced-resolution reconstruction*,
   bukan peningkatan resolusi fisik sensor TIRS (±100 m).
5. **Satu musim** (Juli–September) — variasi musim hujan tidak terwakili.
6. **Pembanding masih satu seed** — model utama sudah diulang 3 seed, tetapi ESPCN,
   VDSR, dan EDSR belum; selisih antar-arsitektur masih mengandung ketidakpastian seed.

---

## 10. Rujukan utama

| Kode | Paper |
|---|---|
| [Dong 2016] | Dong dkk., *Image Super-Resolution Using Deep Convolutional Networks*, TPAMI 2016 |
| [Kim 2016] | Kim dkk., *Accurate Image Super-Resolution Using Very Deep Convolutional Networks*, CVPR 2016 |
| [Shi 2016] | Shi dkk., *Real-Time Single Image and Video SR Using an Efficient Sub-Pixel CNN*, CVPR 2016 |
| [Lim 2017] | Lim dkk., *Enhanced Deep Residual Networks for Single Image SR*, CVPRW 2017 |
| [He 2016] | He dkk., *Deep Residual Learning for Image Recognition*, CVPR 2016 |
| [He 2015] | He dkk., *Delving Deep into Rectifiers* (Kaiming init), ICCV 2015 |
| [Loshchilov 2019] | Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 |
| [Wang 2004] | Wang dkk., *Image Quality Assessment: From Error Visibility to SSIM*, IEEE TIP 2004 |
| [Wilcoxon 1945] | Wilcoxon, *Individual Comparisons by Ranking Methods*, Biometrics 1945 |

Daftar pustaka lengkap (26 rujukan ber-DOI, terverifikasi Crossref) ada di naskah TA
yang disimpan terpisah, dan di [`CHANGELOG.md`](CHANGELOG.md) untuk riwayat perubahan.

---

## 11. Akses dan lisensi

Repository ini **publik** sejak 7 Desember 2026. Kode disediakan untuk keperluan akademik
dan verifikasi kesesuaian implementasi dengan persamaan pada paper rujukan. Dataset
Landsat 8 Collection 2 Level-2 bersifat terbuka (USGS *public domain*).
Lisensi kode: MIT ([`LICENSE`](LICENSE)); batas cakupan di [`NOTICE.md`](NOTICE.md).

Paket eksperimen (kode + dataset siap latih) tersedia di halaman
[Release `lab-2026-12-03`](../../releases/tag/lab-2026-12-03) dan dapat diunduh tanpa
login. Dataset pembimbing sendiri tidak disertakan karena ukuran dan hak pakai; lihat
[`docs/DATASET.md`](docs/DATASET.md).

**Urutan pemeriksaan yang disarankan:**

1. `python scripts/verifikasi_cepat.py` — pastikan model jalan dan angkanya wajar (±5 detik)
2. [§5 Pemetaan persamaan → kode](#5-pemetaan-persamaan--kode) — 14 persamaan vs berkas:baris
3. `backend/src/models/residual_thermal_sr.py` — arsitektur (residual + PixelShuffle + α·tanh)
4. `backend/src/training/trainer.py` — loss L1 bermask (baris 57) dan AdamW (baris 222)
5. `results/exp_004/analisis_bab4.json` + `tabel_4_*.csv` — angka Bab IV
6. [`docs/DATASET.md`](docs/DATASET.md) — isi dataset dan keterbatasannya

Panduan lebih rinci ada di [`CONTRIBUTING.md`](CONTRIBUTING.md).
