# dataset/splits — definisi split

## Status sekarang

| Split | Isi | Keterangan |
|---|---|---|
| `train` | 32.616 patch (scene 2023) | dipakai training |
| `val` | 26.256 patch (scene 2024) | dipakai model selection & angka resmi |
| `test` | **belum ada** | holdout spasial sudah *didefinisikan*, belum *dipisahkan* |

## Holdout spasial (definisi)

`spatial_holdout.json` — blok geografis **lon ≥ 113,0°E** (Malang selatan, Bromo–Semeru, Jember, Banyuwangi):

| | Jumlah |
|---|---|
| Total patch train+val | 58.872 |
| Holdout (calon test) | **12.977 (22,0%)** |
| — berasal dari train | 10.606 |
| — berasal dari val | 2.371 |
| Sisa train setelah dipisah | 22.010 |
| Sisa val setelah dipisah | 23.885 |
| bbox holdout | lon 113,007–114,973 · lat −8,983…−5,413 |

Cara membuat/mengubah definisi:

```bash
# lihat rencana (tidak mengubah apa pun)
python backend/scripts/make_spatial_holdout.py
# tulis definisi (ambang lain, mis. 113.5)
python backend/scripts/make_spatial_holdout.py --lon-min 113.5 --write
# salin file ke processed/patches/test/{hr,lr} (opsional, butuh disk)
python backend/scripts/make_spatial_holdout.py --lon-min 113.0 --write --materialize
```

## Aturan penting (klaim skripsi)

1. **Selama patch holdout masih ada di `train`/`val`, angka apa pun BUKAN uji buta.**
   Model sudah "melihat" wilayah timur saat training → generalisasi ke wilayah itu belum teruji.
2. Untuk klaim generalisasi: keluarkan patch holdout dari `train`/`val`, latih ulang, baru evaluasi `--split test`.
3. Angka resmi yang dipakai sekarang (`final_results_val_full.json`, 57,04 dB) adalah
   **split val (2024)** — bukan holdout. Selalu beri label itu di laporan.
4. Perubahan protokol split = keputusan riset → catat sebagai DEC di Decision Log dan minta persetujuan pembimbing.

## Peta nama patch → koordinat

Nama patch: `{scene_id}_r{row:04d}c{col:04d}`.
Titik pusat patch: `lon = 105,0 + (col*96 + 48) * 0,000269495`, `lat = −5,40 − (row*96 + 48) * 0,000269495`
(semua scene memakai grid bersama hasil clip AOI Jawa). Terverifikasi: patch vs scene MAE = 0,0 pada piksel valid.