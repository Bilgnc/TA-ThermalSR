# Dataset dari Pembimbing — Isi, Hasil, dan Keterbatasannya

Dokumen ini menjelaskan **apa yang sebenarnya ada di dalam dataset** yang diberikan
Mas Ahmad pada 16 November 2026, **apa yang dapat dihasilkan darinya**, dan **apa yang
tidak dapat dihasilkan** — beserta alasan teknisnya.

Ditulis dari pemeriksaan langsung terhadap berkas (`backend/scripts/qa_ee_exports.py`),
bukan dari deskripsi. Rincian per berkas ada di
[`analisa_dataset_EE_20261117.md`](analisa_dataset_EE_20261117.md).

---

## 1. Isi dataset

| Kelompok | Jumlah | Isi | Ukuran |
|---|---:|---|---|
| `*_Landsat_LST_NDVI_*.tif` | 15 | 2 band float64: **band 1 = NDVI**, **band 2 = LST (Kelvin)** | — |
| `*_ERA5_LST_*.tif` | 15 | 1 band float64, LST Kelvin, resolusi 0,1° | — |
| `Study Area.gpkg` | 1 | 3 poligon: `area_sampel_jawa_barat/_tengah/_timur` | — |
| `thermal_data_acquisition.ipynb` | 1 | notebook Google Earth Engine yang mengekspornya | — |
| **Total** | **32** | 3 area × 5 tanggal (Landsat) + 3 area × 5 tanggal (ERA5) | **931 MB** |

15 scene Landsat tersusun dari **3 kelompok kabupaten sampel × 5 tanggal**:

| Area | Kabupaten/kota sampel | Tanggal tersedia |
|---|---|---|
| Jawa Barat (latih) | Bekasi, Karawang, Kota Bekasi | 2020-08-28, 2021-07-30, 2023-07-20, 2024-07-22, 2025-08-26 |
| Jawa Tengah (validasi) | Demak, Jepara, Kota Semarang | 2021-07-25, 2022-08-29, 2023-08-16, 2024-08-18, 2025-07-20 |
| Jawa Timur (uji) | Gresik, Surabaya, Mojokerto, Sidoarjo | 2021-07-25, 2022-08-22, 2023-08-16, 2024-08-18, 2025-07-20 |

Seluruh tanggal berada pada **musim kemarau (Juli–September)** — ini penting: dataset
tidak mewakili musim hujan.

---

## 2. Yang dapat dihasilkan: 2.460 pasangan patch 256 → 64

Dataset tidak dapat dipakai apa adanya, karena berupa raster utuh dengan piksel tidak
valid dan grid yang tidak habis dibagi 256. Praproses
(`backend/scripts/preprocess_ee_patches.py`) melakukan:

1. Konversi Kelvin → Celsius, lalu **mask berbasis rentang fisik 250–345 K**
   (piksel di luar rentang → `NaN`, tidak diikutkan loss maupun metrik).
2. Padding agar dimensi habis dibagi 4 (kebutuhan `PixelShuffle`).
3. Pemotongan **256 × 256** dengan ambang **≥ 90 % piksel valid** per patch.
4. Downsample bicubic 4× → LR **64 × 64**.
5. Normalisasi ke `[0, 1]` dengan rentang `−10 … 90 °C`.

Hasil: **2.460 pasangan patch**, dibagi **spasial per provinsi**:

| Split | Provinsi | Jumlah patch | Peran |
|---|---|---:|---|
| train | Jawa Barat | **1.232** | pelatihan |
| val | Jawa Tengah | **324** | pemilihan model |
| test | Jawa Timur | **904** | angka yang dilaporkan |

Pembagian **per provinsi, bukan acak**: karena tanggal berbeda di area yang sama
menutup areal yang hampir identik (Jaccard area valid **0,87–0,98**), pembagian acak
akan membuat data uji nyaris sama dengan data latih dan angka evaluasi menjadi
optimistis palsu.

Rincian: `dataset/splits/ee_256_split.json` · manifest `dataset/processed/ee_patches_256/manifest.json`.

---

## 3. Hasil yang dicapai pada dataset ini

Model utama (`ResidualThermalSR`, 1.182.913 parameter) pada **904 patch uji Jawa Timur**:

| Metode | PSNR (dB) | Δ vs bicubic | SSIM | MAE (°C) |
|---|---:|---:|---:|---:|
| Nearest | 51,730 | −2,337 | 0,9783 | 0,288 |
| Bilinear | 52,671 | −1,396 | 0,9836 | 0,261 |
| **Bicubic** (baseline) | **54,067** | — | 0,9871 | 0,212 |
| ESPCN | 52,894 | −1,173 | 0,9874 | 0,215 |
| VDSR | 54,043 | −0,024 | 0,9871 | 0,212 |
| EDSR | 54,285 | +0,218 | 0,9895 | 0,183 |
| **ResidualThermalSR** | **55,579** | **+1,513** | **0,9904** | **0,169** |

- Menang pada **904 dari 904 patch** tanpa kecuali (r_rb = 1,000; p = 1,5×10⁻¹⁴⁹).
- Positif di **5 dari 5 tanggal uji** (+1,24 sampai +1,56 dB).
- Diulang pada **3 seed**: 55,583 ± 0,006 dB — keunggulan tidak bergantung pada satu
  undian inisialisasi.

Seluruh angka dapat diperiksa ulang: `results/exp_004/analisis_bab4.json`,
`tabel_4_*.csv`, dan `python scripts/verifikasi_cepat.py`.

---

## 4. Keterbatasan dataset — dan hal yang **tidak** dapat dilakukan

### 4.1 Tidak dapat membuat peta mosaik seluruh Pulau Jawa

**Ini keterbatasan yang paling terasa, dan berpengaruh langsung ke GUI.**

Notebook GEE memilih **satu scene** lalu mengekspornya ke bbox poligon sampel:

```python
landsat_image = landsat_collection.first()        # satu scene WRS path/row
ee.batch.Export.image.toDrive(..., region=roi)    # roi = bbox polygon Study Area
```

Satu scene Landsat hanya mencakup ±180 × 185 km, sedangkan bbox area sampel lebih besar
(hingga 229 km di Jawa Timur) dan tidak sejajar utara. Akibatnya **sebagian bbox berada
di luar footprint scene** dan terekspor sebagai nilai kosong.

Buktinya terlihat pada pola spasial area valid: berbentuk **parallelogram dengan sisi
lurus** mengikuti tepi footprint scene — bukan pola tutupan awan yang berbatas acak.

| Area | Cakupan area sah (diukur terhadap kotak kabupaten sampel) |
|---|---|
| Jawa Barat | 87–99 % |
| Jawa Tengah | **10–13 %** |
| Jawa Timur | 28–87 % |

Konsekuensi konkret:

- Dataset ini **bukan** mosaik Pulau Jawa, melainkan 3 klaster kabupaten.
- **GUI tidak dapat menampilkan peta suhu seluruh Jawa.** Yang dapat ditampilkan adalah
  hasil SR per ubin/patch pada area sampel.
- Mosaik seluruh Jawa hanya mungkin bila scene ditambal (mosaic antar path/row).
  Pengukuran pada grid 30 m menunjukkan mosaic tanggal-sama pun **tidak** menutup bbox:
  satu path hanya mencakup **13,1 %** bbox Jawa Tengah; cakupan ~98 % baru tercapai
  dengan jendela **≥ 8 hari**, yang berarti definisi "satu tanggal" berubah menjadi
  komposit beberapa hari. Ini keputusan metodologis, bukan teknis → **DEC-027**,
  status **ditunda** menunggu keputusan pembimbing.

### 4.2 Tidak ada band `QA_PIXEL` → klaim "bebas awan" tidak dibuat

Yang diekspor hanya `['NDVI', 'Landsat_LST']`. Tidak ada `QA_PIXEL`, `ST_QA`, maupun
band reflektansi mentah. Akibatnya:

- Mask valid **tidak** dibangun dari deteksi awan produk USGS, melainkan dari
  **rentang suhu fisik 250–345 K**. Awan tipis yang suhunya masih wajar ikut ternilai.
- Klaim "piksel bebas awan" **tidak dibuat** dalam laporan.
- Mask tidak dapat dibangun ulang memakai `build_landsat_c2_valid_mask()`
  (`backend/src/data/cloud_masking.py`), sehingga verifikasi ulang masking tidak mungkin
  dilakukan hanya dari dataset ini.

### 4.3 NDVI tidak dapat dipakai sebagai kanal masukan

NDVI harus berada di `[−1, 1]`. Pada data ini **2,6–27 % piksel valid di luar rentang
itu**, dengan nilai ekstrem hingga −5.830 / +7.579. Penyebabnya NDVI dihitung tanpa
`clip` dan tanpa mask di notebook (`(nir−red)/(nir+red)`), sementara reflectance
Landsat L2 hasil skala `×0,0000275 − 0,2` sering negatif sehingga pembagi mendekati nol.

Perbaikan **tidak mungkin dilakukan secara lokal** karena dataset tidak menyertakan
`SR_B4`/`SR_B5` mentah. Karena itu NDVI **tidak** dijadikan kanal masukan model —
model hanya memakai satu band termal.

### 4.4 LST mengandung nilai tak fisis

Rentang LST pada data: **244,1 – 356,0 K** (−29 °C … +83 °C). Untuk Jawa, batas wajar
±250–345 K. Sumbernya `focalMean` dan `composites.mean()` yang mencampur piksel valid
dengan piksel *fill* di tepi mask. Bila dipakai apa adanya, loss dan PSNR akan ditarik
oleh segelintir piksel ekstrem — karena itu masking wajib, bukan opsional.

### 4.5 Grid tidak habis dibagi 256 atau 4

`5281 % 4 = 1`, `3021 % 4 = 1`, `2027 % 4 = 3`, `2767 % 4 = 3`, `2496 % 256 = 192`.
Wajib padding sebelum pemotongan patch, kalau tidak ada baris/kolom terbuang atau
muncul galat *broadcast* pada model 4×.

### 4.6 Tanggal tidak seragam, dan satu tahun hilang

Jawa Barat tidak memiliki tanggal 2022; Jawa Tengah dan Jawa Timur memiliki 2021–2025.
Tanggal antar provinsi juga berbeda beberapa hari pada tahun yang sama. Untuk SR
per-citra ini tidak masalah, tetapi menghalangi analisis deret waktu.

### 4.7 Hanya satu musim

Seluruh 15 scene berada pada Juli–September (musim kemarau). Variasi musim hujan tidak
terwakili, sehingga generalisasi ke kondisi berawan tidak dapat diklaim.

### 4.8 ERA5-Land tidak dipakai sebagai kanal masukan

ERA5-Land disertakan (0,1° ≈ 11 km) tetapi **tidak** dipakai sebagai masukan model:
selisih skalanya ±370× terhadap target 30 m, dan satu nilai ERA5 mencakup ±11 km
sehingga praktis **konstan di dalam satu patch 256²** (±7,7 km) — tidak membawa variasi
spasial di dalam patch. Keputusan: **DEC-028**.

---

## 5. Apa yang diperlukan untuk menutup keterbatasan ini

Permintaan ekspor ulang (v2) sudah disusun dan **ditunda** atas keputusan penulis
(**DEC-027**), karena fokus berpindah ke penyelesaian naskah. Bila dilanjutkan, yang
perlu ditambahkan:

| # | Perbaikan | Alasan |
|---|---|---|
| 1 | **Mosaic antar path/row** (atau jendela ≥8 hari yang dinyatakan eksplisit) | agar cakupan mendekati penuh dan peta seluruh area dapat dibuat |
| 2 | Sertakan **`SR_B4`, `SR_B5`** mentah | agar NDVI dapat dihitung ulang dengan benar |
| 3 | Sertakan **`QA_PIXEL`** | agar masking awan reproducible dan dapat diverifikasi |
| 4 | Sertakan **`ST_QA`** | agar kualitas tiap piksel LST dapat disaring |
| 5 | **float32**, bukan float64 | ukuran turun ±50 % tanpa kehilangan presisi berguna |
| 6 | Tanggal seragam antar area | agar perbandingan antar wilayah adil |
| 7 | Tambahan tanggal musim hujan | agar generalisasi musim dapat diuji |

Tanpa butir 1–3, klaim yang boleh dibuat tetap terbatas seperti yang dinyatakan pada
§4 dokumen ini dan pada bab keterbatasan laporan.

---

## 6. Ringkasan satu paragraf

Dataset yang diberikan berisi **15 scene Landsat (3 klaster kabupaten × 5 tanggal
musim kemarau) + 15 berkas ERA5**, cukup untuk melatih dan menguji model SR 4× pada
satu band termal, tetapi **bukan** mosaik Pulau Jawa: setiap berkas hanya irisan satu
scene sehingga cakupan area sah 87–99 % (Jabar), 10–13 % (Jateng), dan 28–87 % (Jatim).
Dari situ dihasilkan **2.460 patch** dan model mencapai **PSNR 55,579 dB vs bicubic
54,067 dB (+1,513)** pada 904 patch uji. Tiga keterbatasan yang membatasi klaim:
**tidak ada `QA_PIXEL`** (mask memakai rentang fisik, bukan deteksi awan), **NDVI rusak**
(tidak dipakai sebagai masukan), dan **tidak dapat membuat peta mosaik seluruh Jawa**
(GUI hanya menampilkan hasil per ubin pada area sampel).
