# Analisa dataset Earth Engine — `EE_Downloads-20261117T080352Z-1-001`

Tanggal analisa: 2026-11-17 · Folder: `G:\TA\Anthel\EE_Downloads-20261117T080352Z-1-001\EE_Downloads`
Skrip pemeriksa: `backend/scripts/qa_ee_exports.py` · Keluaran angka mentah: `outputs/qa_ee_dataset.json`

Ringkas: isi folder **lengkap secara struktur** (15 pasang Landsat+ERA5 untuk 3 area × 5 tanggal,
plus polygon `Study Area.gpkg` dan notebook GEE), tetapi **belum layak langsung dipakai untuk
training**: 11 dari 15 berkas Landsat hanya 4–15% berisi piksel valid, dan band NDVI-nya
mengandung nilai di luar rentang fisik. Yang bisa dipakai sekarang: ±**548 patch 256×256**
(90%+ valid: 590), terkonsentrasi di Jawa Barat 2020/2021/2025 dan Jawa Timur 2022.

---

## 1. Isi folder

| Kelompok | Jumlah | Catatan |
|---|---|---|
| `*_Landsat_LST_NDVI_*.tif` | 15 | 2 band float64: **band 1 = NDVI**, **band 2 = LST (Kelvin)** |
| `*_ERA5_LST_*.tif` | 15 | 1 band float64, LST Kelvin, resolusi 0.1° |
| `Study Area.gpkg` | 1 | 3 layer polygon: `area_sampel_jawa_barat/_tengah/_timur` (sumber bbox tiap ekspor) |
| `thermal_data_acquisition.ipynb` | 1 | notebook GEE (hanya merekam satu kali jalan: 2021-07-25, ROI Jawa Timur) |
| Total ukuran | 931 MB | float64 + LZW; bisa ±50% lebih kecil bila float32 |

Semua raster: `EPSG:4326`, resolusi Landsat 0.00026949° (≈30 m), `nodata` **tidak diset**
(piksel tidak valid = `NaN` saja), blok 256×256, kompresi LZW.

## 2. Angka per berkas

| Berkas | Ukuran grid (H×W) | Valid | NDVI di [-1,1] | NDVI median | LST median (°C) | LST min/max (K) | Patch 256² penuh |
|---|---|---|---|---|---|---|---|
| CentralJava_Landsat_LST_NDVI_2021-07-25.tif | 5281×3021 | 12.9% | 92.7% | 0.617 | 35.64 | 291.0 / 330.9 | 11 |
| CentralJava_Landsat_LST_NDVI_2022-08-29.tif | 5281×3021 | 3.9% | 73.8% | 0.038 | 32.43 | 287.8 / 328.4 | 0 |
| CentralJava_Landsat_LST_NDVI_2023-08-16.tif | 5281×3021 | 14.2% | 92.9% | 0.540 | 40.61 | 292.1 / 335.3 | 13 |
| CentralJava_Landsat_LST_NDVI_2024-08-18.tif | 5281×3021 | 14.8% | 96.2% | 0.566 | 38.69 | 291.8 / 334.4 | 15 |
| CentralJava_Landsat_LST_NDVI_2025-07-20.tif | 5281×3021 | 14.0% | 91.7% | 0.656 | 32.67 | 273.8 / 327.1 | 13 |
| EastJava_Landsat_LST_NDVI_2021-07-25.tif | 7657×2027 | 13.2% | 80.0% | 0.448 | 30.01 | 286.0 / 348.8 | 21 |
| EastJava_Landsat_LST_NDVI_2022-08-22.tif | 7657×2027 | 73.0% | 88.9% | 0.319 | 28.19 | 249.2 / 345.9 | 137 |
| EastJava_Landsat_LST_NDVI_2023-08-16.tif | 7657×2027 | 11.5% | 87.8% | 0.418 | 29.55 | 293.1 / 351.9 | 17 |
| EastJava_Landsat_LST_NDVI_2024-08-18.tif | 7657×2027 | 10.8% | 80.6% | 0.372 | 29.54 | 288.2 / 356.0 | 16 |
| EastJava_Landsat_LST_NDVI_2025-07-20.tif | 7657×2027 | 11.7% | 83.5% | 0.380 | 29.37 | 294.8 / 342.8 | 18 |
| WestJava_Landsat_LST_NDVI_2020-08-28.tif | 2496×2767 | 100.0% | 87.4% | 0.424 | 36.10 | 281.3 / 341.8 | 87 |
| WestJava_Landsat_LST_NDVI_2021-07-30.tif | 2496×2767 | 99.9% | 84.8% | 0.465 | 35.81 | 266.9 / 345.2 | 83 |
| WestJava_Landsat_LST_NDVI_2023-07-20.tif | 2496×2767 | 29.0% | 100.0% | 0.716 | 34.99 | 297.6 / 330.0 | 16 |
| WestJava_Landsat_LST_NDVI_2024-07-22.tif | 2496×2767 | 27.7% | 100.0% | 0.701 | 34.34 | 244.1 / 327.3 | 14 |
| WestJava_Landsat_LST_NDVI_2025-08-26.tif | 2496×2767 | 100.0% | 89.7% | 0.481 | 34.12 | 290.5 / 338.2 | 87 |

ERA5: grid 15×9 (Jawa Tengah), 21×6 (Jawa Timur), 7×9 (Jawa Barat) dengan hanya
**38–76% sel valid** — bagian laut selalu `NaN` karena ERA5-Land bersifat land-only
(bukan kerusakan berkas). Suhu ERA5 19–32 °C, konsisten dengan LST Landsat (selisih wajar,
ERA5 = skin temperature reanalysis 0.1° ≈ 11 km).

## 3. Temuan kritis (urut dampak)

### T1 — Cakupan: yang diekspor hanya irisan SATU scene Landsat, bukan mosaic
Bukti: peta fraksi valid per berkas membentuk **parallelogram** dengan sisi lurus —
mis. `CentralJava_Landsat_LST_NDVI_2021-07-25.tif` hanya terisi di sudut kanan bawah
(slope tepi kiri −0.379, tepi kanan +0.014); `EastJava` hanya segitiga atas
(slope tepi kanan −0.80). Itu bentuk footprint satu scene (WRS path/row), bukan tutupan awan.
Penyebab di notebook: `landsat_image = landsat_collection.first()`
(`thermal_data_acquisition.ipynb`, cell 2) lalu diekspor dengan `region=roi` (bbox polygon
`Study Area.gpkg`). Satu scene ±180×185 km, sedangkan bbox areanya sampai 229 km (Jawa Timur)
dan polanya tidak sejajar utara—jadi sebagian besar bbox di luar footprint.

Dampak: total area valid seluruh dataset hanya **15.9% (Jateng) / 73.3% (Jatim) / 100% (Jabar)**.
Setelah digabung semua tanggal, hanya **246 lokasi unik** patch 256×256 → **548 patch penuh**
(590 bila ambang 90%). Dibanding potensi areanya (±38.000 patch per tanggal), yang didapat <1%.

> **Koreksi 2026-11-20:** persentase di atas diukur terhadap **bbox** (kotak pembungkus poligon),
> sedangkan wilayah studi sebenarnya jauh lebih kecil (Jateng: poligon 2.368 km² vs bbox
> 14.178 km² = 17%). Diukur terhadap kotak kabupaten sampel, cakupan sebenarnya adalah:
> **Jabar 87–99%, Jateng 10–13%, Jatim 28–87%**. Lihat `docs/analisa_ekspor_v2_20261120.md`.

### T2 — NDVI tidak dapat dipakai apa adanya (bug perhitungan, bukan sekadar outlier awan)
NDVI harus ∈ [−1, 1]. Di data ini **2.6–27% piksel valid di luar rentang itu**
(`EastJava_2021`: 12.6% < −1 dan 7.4% > 1), dengan nilai ekstrem sampai −5.830 / +7.579.
Penyebab: `ndvi = (nir-red)/(nir+red)` dihitung **tanpa clip** dan **tanpa mask**
(`thermal_data_acquisition.ipynb`: `ndvi = nir.subtract(red).divide(nir.add(red))`),
padahal reflectance Landsat L2 hasil skala `×0.0000275 − 0.2` sering **negatif**
(mis. `red = −0.29`, `nir = 0.30` → NDVI = 59). Nilai `0` dari rantai
`unmask(temporalFiller(...))`/`focalMean` memperparah (pembagi ~0).
Karena ekspor hanya menyertakan `NDVI` dan `Landsat_LST`, **perbaikan tidak bisa dilakukan lokal** —
butuh `SR_B4`/`SR_B5` mentah.

### T3 — LST mengandung nilai tak fisis
Rentang LST di data 244.1–356.0 K (−29 °C … +83 °C). Untuk Jawa, batas wajar ±250–345 K.
Sumber: `focalMean(3, 'square')` dan `composites.mean()` (notebook `landsatFill`) yang
mencampur piksel valid dengan piksel fill di tepi mask, plus tidak ada `ST_QA`/clip.
Kalau dipakai apa adanya, loss dan PSNR akan ditarik oleh segelintir piksel ekstrem.

### T4 — Tidak ada QA_PIXEL dan band reflektansi mentah → masking tidak reproducible
Yang diekspor hanya `['NDVI','Landsat_LST']`. Akibatnya: (a) klaim "cloud-free" tidak bisa
diverifikasi ulang; (b) mask valid tidak bisa dibangun ulang dengan
`build_landsat_c2_valid_mask()` (`backend/src/data/cloud_masking.py:233`); (c) NDVI tidak bisa
diperbaiki. Catatan tambahan: di notebook bit QA_PIXEL tertukar label
(`1<<3` dikomentari "cloud shadow", `1<<4` "cloud" — sebenarnya sebaliknya). Mask tetap
terbentuk benar karena keduanya diuji, tetapi komentarnya menyesatkan untuk verifikasi di GitHub.

### T5 — Grid tidak habis dibagi 256 / 4
`5281 % 4 = 1`, `3021 % 4 = 1`, `2027 % 4 = 3`, `2767 % 4 = 3`, `2496 % 256 = 192`.
Wajib padding (seperti catatan gotcha GUI untuk PixelShuffle) sebelum potong patch 256,
kalau tidak ada sisa baris/kolom yang terbuang atau error broadcast di model 4×.

### T6 — Tanggal tidak seragam antar area dan satu tahun hilang
Jawa Barat: 2020, 2021, **2023, 2024, 2025** (tanpa 2022); Jawa Tengah & Timur: 2021–2025.
Tanggal beda beberapa hari antar provinsi pada tahun yang sama (mis. 2021: 07-25 vs 07-30).
Untuk SR per-citra ini tidak masalah, tetapi menghalangi analisis temporal seri waktu
dan membuat jumlah tanggal per area tidak seimbang.

### T7 — Risiko kebocoran train/val tinggi
Jaccard area valid antar tanggal dalam satu provinsi **0.87–0.98** (Jateng, 4 dari 5 tanggal)
— artinya tanggal yang berbeda hampir menutup areal yang sama. Split acak per patch akan
membuat val hampir identik dengan train. Split harus **per wilayah/spasial** (dan per tanggal
hanya sebagai held-out tambahan), bukan random.

### T8 — Satuan dan skema tidak cocok dengan pipeline repo
Pipeline yang ada memanggil `load_landsat_st()` yang mengharapkan **DN mentah ST_B10**
lalu `DN × 0.00341802 + 149.0 − 273.15` (`backend/src/data/preprocessing.py:20-33,48`).
Berkas EE ini sudah berupa **LST Kelvin siap pakai**; kalau dimasukkan ke jalur lama,
hasilnya angka palsu tanpa error (silent). Selain itu
`preprocess_java_patches.py` hanya mencari `*_ST_B10.tif` (`:256`) + sidecar QA
dan `*_era5_lst.tif` (`:263`), serta tetap memakai `PATCH_SIZE_HR = 96` (`:62`).
Jadi perlu adaptor baru / penamaan ulang, dan patch size harus 256 (keputusan bimbingan 16 Nov).

## 4. Permintaan ekspor ulang (siap dikirim ke Mas Ahmad)

1. **Mosaic per tanggal**, bukan `collection.first()`: `collection.filterDate(...).mosaic()`
   atau `.median()` setelah `maskL8clouds`, agar seluruh polygon sampel terisi.
   Kalau tetap per scene: ekspor **satu berkas per scene ID** dan penamaan memuat
   `LANDSAT_PRODUCT_ID` (mis. `LC08_L2SP_122065_20230720`), bukan hanya nama provinsi.
2. **Sertakan band mentah**: `SR_B4`, `SR_B5`, `ST_B10` (DN uint16) + `QA_PIXEL`
   (+ `ST_QA` bila perlu). Skala & masking dikerjakan di Python supaya bisa diaudit.
3. `scale=30`, `crs='EPSG:32648'` (UTM 48S) atau tetap 4326 — pilih satu dan konsisten;
   pilih juga `nodata=0` eksplisit.
4. Ekspor **float32** (bukan float64) untuk menghemat ±50% ukuran.
5. `region` = polygon sampel (`study_area.geometry()`, bukan `.bounds()`), agar tidak ada
   area di luar wilayah kajian.
6. Rentang tahun seragam untuk ketiga area (mis. 2020–2025 semua), sebutkan
   `CLOUD_COVER` dan `DATE_ACQUIRED` di nama berkas.

## 5. Rencana kerja sampai 23 Nov (dengan data yang ada)

1. **Adaptor dataset EE** (tanpa mengubah berkas mentah):
   `LST_K − 273.15 → °C`, mask = `isfinite & (250 K ≤ LST ≤ 345 K)`, `NDVI` di-clip atau
   dibuang sebagai kanal masukan sampai diekspor ulang (T2), pad grid ke kelipatan 256.
2. **Ekstraksi patch 256 HR → 64 LR** (bicubic 4×, `make_lr(...)` di
   `backend/src/data/preprocessing.py:156`) dari berkas yang layak:
   Jabar 2020/2021/2025 (257) + Jatim 2022 (137) → **±394 patch**, 11 berkas lain
   menambah ±154 patch (banyak di antaranya 0 karena <1 patch penuh).
3. **Split spasial** (bukan random) mis. Jawa Barat = train, Jawa Timur 2022 = val,
   Jawa Tengah = test — didokumentasikan di `docs/decision_log.md`.
4. **Latih 1 model CNN** dari yang sudah ada (`ResidualThermalSR`, ESPCN, VDSR, EDSR) dengan
   konfigurasi 256→64, laporkan PSNR/SSIM hanya pada piksel bermask.
5. Kirim skrip ke GitHub (branch `codex/<topik>`, bukan `main`) + dokumen pemetaan
   persamaan paper ↔ kode, sesuai poin 4 bimbingan.

Angka di dokumen ini bisa direproduksi ulang dengan:

```bash
.venv/Scripts/python.exe backend/scripts/qa_ee_exports.py \
  --dir EE_Downloads-20261117T080352Z-1-001/EE_Downloads \
  --json outputs/qa_ee_dataset.json
```