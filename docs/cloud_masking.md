# Cloud Masking (QA_PIXEL) — Landsat Collection 2 Level-2

Dokumen ini menjelaskan cloud masking yang dipakai proyek Thermal Image
Super-Resolution: definisi, aturan bit, urutan pipeline, batasan scene tunggal,
dan hal yang masih menunggu persetujuan pembimbing.

> **Bukan cloud removal.** Proyek ini **tidak** menebak atau mengarang nilai
> suhu di piksel awan. Yang dilakukan adalah (1) *cloud masking* — mengecualikan
> piksel tidak sah, dan (2) *cloud-free compositing* — hanya bila ada beberapa
> scene sejauh waktu dekat, dengan label **temporal composite**.

---

## 1. Dua konsep yang dipisah tegas

| Konsep | Yang dilakukan | Label yang WAJIB dipakai | Status di proyek |
|---|---|---|---|
| **Cloud masking** | Deteksi & pengecualian piksel *fill*, *dilated cloud*, *cirrus*, *cloud*, *cloud shadow* memakai QA_PIXEL. Piksel ter-mask = NoData/NaN. | "ter-mask", "tidak valid" | Aktif (`cloud_mask.enabled: true`) |
| **Cloud-free compositing** | Piksel cloudy digantikan agregasi observasi valid dari scene lain (median lintas-waktu). | **"temporal composite"** — bukan rekonstruksi, bukan data observasi tunggal | `PENDING_SUPERVISOR_APPROVAL`, default nonaktif |

Istilah *cloud removal* dan *inpainting* **tidak** dipakai untuk operasi ini,
karena keduanya menyiratkan penciptaan nilai suhu baru.

### Batasan scene tunggal

Untuk **satu** scene:

* piksel cloudy tetap mask/NoData;
* **tidak** diisi dengan interpolasi spasial seolah nilai suhu itu benar;
* **tidak** ada penebakan awan dari ST_B10 saja;
* inpainting **bukan** default.

---

## 2. Aturan bit QA_PIXEL

Modul: `backend/src/data/cloud_masking.py`.

Bit yang didukung (nilai = indeks bit pada band `QA_PIXEL`):

| Bit | Flag | Default |
|---|---|---|
| 0 | Fill | dimask |
| 1 | Dilated Cloud | dimask |
| 2 | Cirrus | dimask |
| 3 | Cloud | dimask |
| 4 | Cloud Shadow | dimask |
| 5 | Snow | **tidak** dimask (default aman untuk Indonesia) |
| 6 | Clear | tidak dimask (indikator, bukan masker) |
| 7 | Water | tidak dimask |

Bitmask gabungan default = `0b00011111` = **31**.

Band `QA_RADSAT` (bila ada): saturasi **TIR-1** (bit 8, relevan untuk `ST_B10`),
*terrain occlusion* (bit 1), dan *dropped* (bit 10) **ditandai eksplisit** dan
dilaporkan di `info["flags"]` — bukan dibuang diam-diam.

Komplementer: piksel dengan `ST_B10 <= 0`, `NaN`, atau sama dengan `nodata`
metadata juga ditandai tidak valid (`flag dn_invalid`).

### Fungsi utama

```python
decode_qa_pixel(qa_array, bits=None)                     -> dict[flag, mask_bool]
decode_qa_radsat(qa_array, bits=None)                    -> dict[flag, mask_bool]
build_landsat_c2_valid_mask(qa_pixel, st_b10, qa_radsat, config, nodata)
                                                         -> (valid_mask, info)
apply_mask(array, valid_mask, fill_value=np.nan)         -> float array
masked_statistics(array, valid_mask)                     -> dict statistik
summarize_mask(valid_mask, flags)                        -> dict ringkasan
patch_valid_fractions(valid_mask, patch_size, stride)    -> 2D fraksi valid
select_patch_origins(valid_mask, patch_size, min_valid_fraction, stride)
reject_low_valid_patches(valid_mask, patch_size, min_valid_fraction, stride)
temporal_median_composite(images, valid_masks, method, min_observations)
add_landsat_c2_cloud_mask(image, keep_bands)             # Earth Engine
gee_qa_mask_summary()                                    # audit, offline
```

---

## 3. Urutan pipeline aktual

```
ST_B10 (+ QA_PIXEL, + QA_RADSAT bila ada)
        │
        ▼
1. CLOUD MASKING  (QA_PIXEL)      ← piksel tidak sah ditandai, NILAI TIDAK DIISI
        │
        ▼
2. Konversi suhu ke Celsius (skala resmi Landsat C2 L2)
        │
        ▼
3. Normalisasi / clip  (statistik HANYA dari piksel valid)
        │
        ▼
4. Tiling patch  (patch < minimum_valid_fraction_per_patch DITOLAK)
        │   → hr/, lr/, mask/
        ▼
5. Degradasi sintetik LR → Super-resolution
        │
        ▼
6. Metrik  (HANYA piksel valid; valid_mask dibawa sampai tahap ini)
```

### Aturan yang ditegakkan

1. Statistik suhu, normalisasi, patching, **training**, evaluasi, dan metrik
   hanya memakai piksel valid.
2. Patch dengan proporsi piksel valid < `minimum_valid_fraction_per_patch`
   (default **0,80**) ditolak/dilabeli — lihat `mask/` dan
   `reject_low_valid_patches()`.
3. **NoData tidak pernah diubah menjadi 0** sebelum mask disimpan; nol ikut
   terhitung sebagai suhu dan mencemari metrik serta training. Piksel tidak
   valid tetap `NaN` di HR dan mask biner disimpan di `<split>/mask/`.
4. `valid_mask` dipakai sampai tahap evaluasi:
   `calculate_metrics(..., valid_mask=...)` menghitung PSNR/MAE pada piksel
   valid, dan SSIM dari peta SSIM (`full=True`) yang dirata-ratakan hanya di
   piksel valid.
5. `ThermalSRLoss.forward(pred, target, mask)` menghitung loss bergradien
   hanya di piksel valid (target `NaN` dinetralkan lebih dulu supaya
   `0 * NaN` tidak menyebar).
6. Hasil composite lintas-waktu **tidak** dipakai sebagai ground truth tanpa
   label "temporal composite".

---

## 4. Ekspor GEE (`backend/scripts/export_java_gee.py`)

Ekspor tidak lagi hanya `ST_B10`:

* koleksi `LANDSAT/LC08/C02/T1_L2` / `LANDSAT/LC09/C02/T1_L2`, difilter AOI
  (Pulau Jawa), rentang tanggal, dan batas `CLOUD_COVER`;
* band `ST_B10` + `QA_PIXEL`;
* mask QA_PIXEL dijalankan di Earth Engine (`add_landsat_c2_cloud_mask`)
  sebelum ekspor produk bersih;
* artefak QA dan statistik disimpan terpisah agar dapat diaudit.

Keluaran:

| Keluaran | Lokasi |
|---|---|
| ST_B10 mentah (dipertahankan) | `<scene>_ST_B10.tif` |
| ST_B10 ter-mask | `dataset/interim/cloud_masked/<scene>_ST_B10_masked.tif` |
| Band QA untuk audit | `<scene>_QA_PIXEL.tif` |
| Laporan per scene | `dataset/metadata/cloud_reports/<scene>_cloud_export.json` |
| Ringkasan QC | `outputs/cloud_qc/ge_export_summary.json` |

Metadata laporan mencatat: scene ID, tanggal, cloud cover metadata, skala, AOI,
aturan bit QA, dan nama keluaran. **Persentase piksel valid dihitung saat data
ter-mask benar-benar dibaca** (bukan diklaim sebelum ada hasil).

Perintah:

```bat
:: hanya menyusun laporan + rencana task (tidak butuh auth/kuota GEE)
.venv\Scripts\python.exe backend\scripts\export_java_gee.py --dry-run
:: ekspor sesungguhnya (mengubah Drive + kuota → butuh persetujuan)
.venv\Scripts\python.exe backend\scripts\export_java_gee.py --landsat
:: tanpa produk ter-mask
.venv\Scripts\python.exe backend\scripts\export_java_gee.py --landsat --no-masked
```

> Ekspor sesungguhnya **belum dijalankan** pada sesi ini: project GEE masih
> bermasalah izin (`serviceusage.services.use`) dan menjalankan task ekspor
> mengubah kuota Drive → menunggu persetujuan pengguna.

---

## 5. Validasi upload (`backend/src/data/upload_validator.py`)

`check_cloud_qa()` menambahkan temuan berikut:

| Kode | Level | Arti |
|---|---|---|
| `CLOUD_QA_PRESENT` | info | QA_PIXEL / QA pendamping / laporan cloud mask ditemukan; cloud-valid fraction dilaporkan |
| `CLOUD_QA_MISSING` | warning | Hanya `ST_B10`. Awan/cirrus/shadow **tidak** bisa dideteksi → citra **tidak boleh** disebut cloud-free; status `usable_with_warning_no_qa` |
| `NOT_SUITABLE_FOR_TRAINING` | error | Valid fraction < ambang (default 0,80) → `not_suitable_for_training` |
| `CLOUD_QA_READ_FAILED` | warning | Band QA ada tetapi gagal diproses (QC opsional tidak menggagalkan validasi) |

Sumber QA yang dikenali: QA_PIXEL di dalam berkas (multiband), berkas QA
pendamping (`find_qa_sidecar`), atau `dataset/metadata/cloud_reports/*.json`.

---

## 6. GUI (`frontend/app.py`)

Alur demo:

```
1. Pilih sumber data → 2. Validasi data → 3. Quality control / cloud mask
   → 4. Preview sebelum & sesudah masking → 5. Preprocessing → 6. Synthetic LR
   → 7. Super-resolution → 8. Metrik & unduhan
```

Panel **"Quality Control Citra (Cloud Mask)"** menampilkan:

* citra suhu sebelum masking;
* visualisasi mask valid / cloud / cirrus / dilated / shadow / fill;
* citra setelah masking (NaN = tidak valid);
* persentase piksel valid, jumlah piksel per flag, statistik suhu (hanya valid);
* keputusan kelayakan: *layak* / *usable with warning* / *tidak layak diproses*;
* peringatan eksplisit bila `QA_PIXEL` tidak ada.

Gerbang metrik: bila piksel valid < 50%, metrik SR **tidak ditampilkan** (acuan
perbandingan tidak sah). Bila valid < ambang patch, metrik ditampilkan dengan
peringatan bahwa angkanya hanya demo tile.

Input berat memakai `st.form` (+ tombol "Hitung ulang QC"); pembacaan raster
dan QC di-cache dengan `@st.cache_data`, model/sumber dengan `@st.cache_resource`.
Ambang valid patch dapat diubah di panel QC, tanpa memicu ulang proses SR.

---

## 7. Test

```bat
.venv\Scripts\python.exe -m pytest tests\test_cloud_masking.py -v
.venv\Scripts\python.exe -m pytest tests\ -q
```

Cakupan `tests/test_cloud_masking.py` (32 test):

* decode semua bit `QA_PIXEL` (dan pemisahan bit);
* masking `cloud`, `cirrus`, `cloud_shadow`, `dilated_cloud`, `fill`;
* `snow` default tidak dimask, bisa dinyalakan lewat config;
* validitas `ST_B10` (DN ≤ 0, NaN, `nodata`);
* saturasi TIR-1 (`QA_RADSAT`) ditandai & dilaporkan;
* statistik valid fraction dan rejeksi patch (`minimum_valid_fraction`);
* `apply_mask` menghasilkan `NaN`, bukan 0;
* fallback jujur tanpa `QA_PIXEL` (tanpa klaim cloud-free);
* integrasi preprocessing (array) — NaN di luar mask;
* parsing blok `cloud_mask` dari `configs/exp_001.yaml`;
* temporal composite: label, `min_observations`, validasi input;
* aturan mask GEE (offline) + impor skrip ekspor tanpa `ee.Initialize`;
* metrik evaluator ber-mask;
* validator: `CLOUD_QA_MISSING`, `CLOUD_QA_PRESENT`, `NOT_SUITABLE_FOR_TRAINING`;
* dataset membawa `mask` + loss bermask (NaN tidak merusak loss).

Hasil nyata: **32 passed**; seluruh suite **225 passed, 2 warnings**.

---

## 8. Kondisi data saat ini (jujur)

* Scene mentah di `dataset/raw/landsat_java/*.tif` berisi **hanya `ST_B10`** —
  **tidak ada `QA_PIXEL`**. Modul masking sudah siap, tetapi pada data yang ada
  sekarang praktiknya berjalan di jalur `st_b10_only` (fill/NoData saja) dan
  GUI + validator menampilkan peringatan `CLOUD_QA_MISSING`.
* Untuk mengaktifkan masking awan sungguhan, perlu ekspor ulang scene dengan
  `QA_PIXEL` (lihat §4) — menunggu persetujuan karena mengubah kuota Drive dan
  data pada project GEE yang masih bermasalah izin.
* Angka laporan yang sudah ada (`final_results_val_full.json`, dll.) berasal dari
  patch lama yang dibangun **sebelum** mask QA — patch di `<split>/mask/` ada
  hanya untuk data yang dibangun ulang. Rebuild dataset + retraining dengan mask
  belum dilakukan (lihat PENDING di bawah).

---

## 9. PENDING / menunggu persetujuan pembimbing

| Item | Status | Catatan |
|---|---|---|
| Cloud-free temporal composite (median lintas-waktu) | `PENDING_SUPERVISOR_APPROVAL` | default `enabled: false`; hasil wajib berlabel "temporal composite" |
| Cakupan wilayah (Jawa → Indonesia, batas kecamatan) | `FUTURE_SCOPE` | lihat `Obsidian/07_Dataset_Methodology/Rancangan Dataset Dinamis GEE (FUTURE).md` |
| Rebuild dataset + retraining dengan mask QA | belum dijalankan | butuh ekspor ulang scene ber-QA_PIXEL dan waktu training |
| Holdout spasial | `PENDING_SUPERVISOR_APPROVAL` | lihat `dataset/splits/README.md` |
| Mask `snow` untuk konteks Indonesia | default nonaktif | dapat diaktifkan lewat `cloud_mask.mask_snow: true` |