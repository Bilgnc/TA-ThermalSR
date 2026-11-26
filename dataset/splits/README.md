# dataset/splits — definisi split dataset EE

## Split yang dipakai (angka resmi)

`ee_256_split.json` — satu-satunya berkas split yang berlaku sekarang.

| Split | Provinsi | Jumlah patch | Peran |
|---|---|---:|---|
| `train` | Jawa Barat | **1.232** | pelatihan |
| `val` | Jawa Tengah | **324** | pemilihan model (*early stopping*) |
| `test` | Jawa Timur | **904** | **angka yang dilaporkan** |

Pembagian **spasial per provinsi**, bukan acak. Alasannya: tanggal berbeda pada area
yang sama menutup areal yang hampir identik (Jaccard area valid **0,87–0,98**),
sehingga split acak akan menempatkan patch yang hampir sama di latih dan uji —
angka evaluasi menjadi optimistis palsu.

Isi berkas juga mencatat protokol praprosesnya:

```json
{ "patch": 256, "lr_patch": 64, "scale": 4,
  "temp_min": -10.0, "temp_max": 90.0,
  "lst_valid_k": [250, 345] }
```

## Nama patch

`{Area}_{YYYY-MM-DD}_r{row:05d}c{col:05d}`, mis. `EastJava_2021-07-25_r02944c00000`.

- `row`/`col` = indeks patch pada grid 256 piksel, bukan koordinat.
- Area: `WestJava` (latih), `CentralJava` (validasi), `EastJava` (uji).

## Berkas lain di folder ini

`spatial_holdout.json` berasal dari **dataset lama** (Landsat 9, 58.872 patch, protokol
holdout lon ≥ 113,0 °E) dan **tidak dipakai** oleh pipeline dataset EE. Berkas itu
hanya ada di repo kerja sebagai jejak protokol lama; **tidak disertakan** di repository
publikasi. Jangan dipakai untuk eksperimen baru.

## Aturan

1. Mengubah split = keputusan riset. Catat sebagai keputusan di `docs/decision_log.md`
   dan minta persetujuan pembimbing (lihat DEC-022…DEC-026).
2. Jangan mengevaluasi pada split yang patch-nya juga ada di latih. Untuk data ini,
   pembagian per provinsi sudah menjamin hal itu.
3. Angka resmi hanya boleh dihitung dari split `test` (Jawa Timur, 904 patch).
   Angka pada subset kecil (mis. `dataset/uji_verifikasi/`, 30 patch) hanya untuk
   memeriksa bahwa program berjalan — bukan untuk dilaporkan.
