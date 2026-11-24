# Analisa ekspor ulang dataset EE (v2) — 2026-11-20

Status: **DITUNDA** menunggu keputusan pembimbing (opsi A/B/C di bawah).
Sumber angka: Earth Engine project `thermal-ta`, diukur pada resolusi native 30 m
(`reduceRegion(scale=30)`), bukan sampel 300 m.

## Ringkas

Ekspor pertama (kiriman pembimbing) hanya memuat **satu path Landsat per tanggal**
karena memakai `collection.first()`. Percobaan ekspor ulang menunjukkan bahwa
memperbaiki itu saja **tidak cukup**: mosaic pada tanggal yang sama tetap tidak menutup
area, karena satu path hanya melintasi sebagian bbox. Cakupan penuh baru tercapai bila
beberapa tanggal digabung.

## Angka terukur (cakupan bbox pada 30 m)

| Area (contoh tanggal) | Tanggal sama | +8 hari | +16 hari | +24 hari |
|---|---|---|---|---|
| Jawa Tengah (2021-07-25) | **13,1%** (2 scene) | **98,0%** (4) | 98,0% (4) | 99,6% (8) |
| Jawa Timur (2022-08-22) | **87,8%** (3 scene) | **97,7%** (5) | 97,7% (5) | 98,0% (10) |

## KOREKSI PENTING: bbox bukan wilayah studi

Ekspor memakai `study_area.geometry().bounds()` — kotak pembungkus poligon, bukan poligonnya.
Kotak itu 1,8–5,9× lebih besar dari area sampel sebenarnya:

| Area | Poligon (3–4 kabupaten) | Bbox | Poligon = … bbox |
|---|---|---|---|
| Jawa Barat | 3.378 km² | 6.137 km² | 55% |
| Jawa Tengah | 2.368 km² | 14.178 km² | 17% |
| Jawa Timur | 3.301 km² | 13.785 km² | 24% |

Karena itu persentase di atas **menyesatkan**. Diukur terhadap **kotak kabupaten sampel**
(`Study Area.gpkg`, geometri disimpan sebagai *curved polygon* sehingga dipakai bbox per-fitur
dari indeks spasial `rtree_*`), hasil semuanya:

| Area | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| Jawa Barat | 86,8% | 95,3% | — | 99,2% | 99,5% | 99,0% |
| Jawa Tengah | — | 9,9% | 12,0% | 11,6% | 12,6% | 10,3% |
| Jawa Timur | — | 43,6% | 86,9% | 32,4% | 27,6% | 30,9% |

Bacaan:

- **Jawa Barat sehat** (87–99%) — hampir tidak perlu diperbaiki.
- **Jawa Tengah konsisten ~10–13%** — hanya sepersepuluh wilayah sampel (Demak, Jepara,
  Kota Semarang) yang terwakili; split validasi dibangun dari sisa ini.
- **Jawa Timur bervariasi** (27–87%) — hanya 2022 yang baik.

Ini mengubah prioritas: masalah terbesar bukan "semua area", melainkan **Jawa Tengah**,
disusul Jawa Timur. Sekaligus menjelaskan mengapa memperbaiki `first()` saja tidak cukup:
kabupaten sampel berada di pesisir utara, sementara path yang lewat tanggal itu hanya
menyinggung sebagian kecil wilayah tersebut.

## Angka lama (bbox) yang perlu dikoreksi di dokumen lain

`docs/analisa_dataset_EE_20261117.md` menulis "Jateng 15,9% · Jatim 73,3% · Jabar 100%".
Angka itu benar **relatif terhadap bbox**, tetapi bukan relatif terhadap wilayah studi.
Acuan yang dipakai untuk keputusan adalah tabel kotak kabupaten di atas.

Mask awan **bukan** penyebab utama: pada kasus Jawa Tengah, cakupan tanpa mask awan dan
dengan mask awan sama-sama 13,1%. Scene yang tersedia justru cukup cerah
(cloud cover 6,0% dan 1,5%).

Scene pada 2021-07-25 untuk bbox Jawa Tengah hanya:
`LC08_L2SP_119064_20210725` (path/row 119/64) dan `LC08_L2SP_119065_20210725` (119/65).
Path tetangga (120) tidak terekam hari itu.

## Konsekuensi

Ekspor v2 dengan jendela 0 hari **sudah dijalankan lalu dibatalkan**: 5 task selesai,
10 dibatalkan di Earth Engine, dan 5 berkas yang sempat terunduh (13,1% valid) dihapus
karena tidak layak. Yang disimpan hanya script dan manifest:

- `backend/scripts/export_ee_v2.py` — ekspor (mosaic + `SR_B4/SR_B5/ST_B10/QA_PIXEL`)
- `backend/scripts/download_ee_v2.py` — unduh dari Drive folder `ThermalSR_EE_v2`
- `dataset/metadata/ee_v2_export_tasks.json` — 15 task ID (jejak audit)
- `backend/scripts/preprocess_ee_patches.py --mode raw --pattern "*_v2_*.tif"` —
  adaptor yang menghitung NDVI dari `SR_B4/B5` (dengan clip) dan mask dari `QA_PIXEL`

## Tiga opsi definisi dataset (menunggu keputusan)

| Opsi | Cakupan | Arti | Catatan |
|---|---|---|---|
| **A. Jendela +8 hari** | ~98% | Satu "tanggal" = komposit scene dalam 8 hari | Paling dekat ke tanggal asli; LST antar scene bisa beda ±1–2 °C |
| **B. Median musim kemarau** (mis. Jul–Agu) | ~99% | Komposit median 2 bulan | Lazim di literatur LST/NDVI; perlu penjelasan metodologi lebih panjang |
| **C. Tetap satu tanggal** | 13–88% | Sama seperti kiriman | Jawa Tengah tidak layak pakai |

## Yang TIDAK berubah

Hasil exp_002/exp_003/exp_004 dan perbandingan arsitektur tetap sah: semuanya dihitung
dari dataset v1 (kiriman pembimbing) dan tidak tersentuh proses ini.

## Pelajaran teknis (untuk QA berikutnya)

Pengukuran cakupan dengan `reduceRegion(scale=300)` **menyesatkan** — pada skala 300 m
GEE menyampel sebagian kecil piksel 30 m, sehingga mosaic 13% pun terbaca "100%".
Selalu ukur cakupan pada resolusi native (30 m) dengan `maxPixels` besar.
