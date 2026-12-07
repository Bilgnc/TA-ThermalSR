# Cakupan lisensi

Berkas `LICENSE` berisi teks **MIT** apa adanya (tanpa modifikasi) agar dapat
dideteksi otomatis oleh GitHub dan pemindai lisensi. Dokumen ini menjelaskan
**apa yang tercakup dan apa yang tidak**.

## Tercakup MIT

Seluruh kode sumber di repository ini:

- `backend/` — modul data, model, training, evaluasi, inferensi
- `frontend/` — purwarupa Streamlit dan menu Tkinter
- `tests/` — unit test
- `configs/` — konfigurasi eksperimen
- `scripts/` — skrip pendukung
- `tools/` — alat sinkronisasi

## Tidak tercakup MIT

| Objek | Status hak cipta |
|---|---|
| **Naskah Tugas Akhir** (disimpan terpisah, tidak dipublikasikan) | Hak cipta penulis. Kutipan mengikuti kaidah sitasi ilmiah, bukan lisensi perangkat lunak. |
| **Data Landsat 8 C2 L2** | Domain publik USGS. Diakses via Google Earth Engine dengan Syarat Layanan Google. Tidak disertakan di repository. |
| **PDF paper pihak ketiga** (`paper/`, bila ada) | Hak cipta masing-masing penulis dan penerbit. Disimpan hanya untuk studi; tidak di-commit (lihat `.gitignore`). |
| **Bobot model** (`*.pth`) | Disertakan seadanya untuk reproduksi hasil yang dilaporkan (4 berkas, ±35 MB, seluruhnya di `outputs/checkpoints/`). Bila ingin memperkecil, berkas ini boleh dihapus lalu dibangun ulang dari konfigurasi yang tersedia. |
| **Gambar hasil olahan** (`docs/gambar/`) | Dibuat dari data domain publik; boleh dipakai dengan atribusi ke repository ini. |

## Sitasi

Metadata sitasi tersedia di `CITATION.cff`. GitHub menampilkan tombol
*Cite this repository* di halaman utama.

## Pertanyaan

Bila ragu mengenai cakupan untuk keperluan tertentu (misalnya penggunaan
komersial atas kode, atau penggunaan ulang gambar di publikasi lain), hubungi
penulis lebih dulu.
