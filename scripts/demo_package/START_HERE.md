# START HERE — Paket Demo Bimbingan TA (Thermal Super Resolution)

Paket ini **sudah berisi Python portabel + semua pustaka + aset hasil**. Tidak perlu internet,
tidak perlu memasang apa pun di laptop.

---

## 1. Pindahkan paket ke laptop

Pilih salah satu:

| Cara | Langkah |
|---|---|
| **USB / flashdisk** (paling aman) | Salin **seluruh folder `TA_Demo`** ke flashdisk, lalu salin ke laptop di `C:\TA_Demo` |
| OneDrive | Salin berkas `TA_Demo_Laptop.zip`, lalu **ekstrak** di laptop ke `C:\TA_Demo` |
| LAN/kabel data | Salin folder seperti USB |

> **Jangan** dijalankan langsung dari dalam folder OneDrive yang tersinkron (berat & bisa terkunci).
> **Jangan** taruh di `C:\Program Files` (butuh izin admin). Taruh di `C:\TA_Demo`.

## 2. Pasang sekali saja (2–5 menit, tanpa internet)

Klik dua kali:

```
setup_demo.bat
```

Skrip ini memasang pip dan pustaka (torch CPU, streamlit, rasterio, dll.) dari folder `WHEELS`
ke dalam Python portabel di folder `PYTHON`. Diakhiri pemeriksaan otomatis yang mencetak
**"HASIL: SEMUA SIAP"**.

## 3. Jalankan demo

Klik dua kali:

```
run_demo.bat
```

Browser terbuka otomatis di **http://localhost:8501**. Tutup jendela hitam untuk menghentikan.

---

## 4. Urutan demo yang disarankan (untuk bimbingan)

1. **Ringkasan metrik** — PSNR model **59,77 dB** vs bicubic **57,78 dB**; SSIM 0,9942 vs 0,9915; MAE 0,00129 vs 0,00170 (setara **0,14 °C vs 0,19 °C**). Semua dari **26.335 patch validasi penuh** (bukan subset), protokol degradasi **bicubic 4×**.
2. **Panel Quality Control cloud masking** — jelaskan bahwa piksel awan **tidak ditebak**: tetap NoData dan dibuang dari loss/metric. Tunjukkan persentase piksel valid.
3. **Super-resolution satu patch (hidup)** — unggah/ambil patch LR, lihat hasil SR + bicubic berdampingan beserta PSNR/SSIM patch itu. Di CPU ini berjalan dalam hitungan milidetik.
4. **Peta suhu Pulau Jawa** — peta SR 4× (8.808 × 2.767 piksel, 9.220.809 piksel valid) dibaca dari `demo_bundle/` (read-only; render ulang dimatikan di mode demo).
5. **Kurva pelatihan & perbandingan model** — tunjukkan bahwa keunggulan **sistematis**: uji berpasangan Wilcoxon, tingkat kemenangan 99,91% terhadap bicubic, 75,71% terhadap EDSR.
6. **Laporan Bab I** — ada di folder `LIHAT_HASIL\laporan` (DOCX & PDF, 12 halaman, 23 rujukan terverifikasi).

## 5. Jika ada masalah

| Gejala | Solusi |
|---|---|
| Diminta menjalankan setup terus | Jalankan `setup_demo.bat`, tunggu sampai muncul "HASIL: SEMUA SIAP" |
| Port 8501 sudah dipakai | Tutup program lain, atau jalankan: `PYTHON\python.exe -m streamlit run frontend\app.py --server.port 8502` |
| Browser tidak terbuka | Buka manual `http://localhost:8501` |
| Windows SmartScreen memblokir .bat | Klik kanan berkas → Properties → centang **Unblock** → OK |
| Python/program tetap gagal | **Pakai folder `LIHAT_HASIL`** — semua hasil (peta, gambar, laporan DOCX/PDF, metrik) bisa dibuka tanpa program |
| Ingin memeriksa ulang paket | `PYTHON\python.exe PAKET_cek_cepat.py` |

## 6. Apa yang bisa dan tidak bisa di laptop ini

| Bisa (mode demo) | Tidak bisa (butuh server/GPU kampus) |
|---|---|
| Menjalankan seluruh GUI, membaca semua metrik & aset hasil | Melatih ulang model (butuh GPU; ±5 jam di RTX 2060) |
| SR satu patch secara hidup di CPU (millidetik per patch) | SR satu scene penuh di CPU (perkiraan ±33 jam) |
| Menampilkan peta Jawa hasil SR (dari `demo_bundle/`) | Merender ulang mosaik Jawa (butuh RAM ±6,7 GB) |
| Ekspor/preview metrik & gambar paper | Inferensi 20 scene ulang |

> Mode demo aktif otomatis lewat `DEMO_MODE=1` di `run_demo.bat`; proses berat diganti pembacaan aset pra-hitun.

## 7. Isi paket

| Folder | Isi |
|---|---|
| `frontend/`, `backend/`, `configs/`, `scripts/`, `tests/`, `docs/` | Kode program (GUI, model, evaluator, skrip) |
| `PYTHON/` | Python 3.14 portabel (tidak perlu memasang Python di laptop) |
| `WHEELS/` | Semua pustaka (.whl) untuk pemasangan offline |
| `demo_bundle/` | Aset hasil pra-hitun (peta, patch demo, metrik, kurva pelatihan) — 48,6 MB |
| `outputs/` | `best_model.pth` (epoch 38) + riwayat latihan + grafik |
| `results/metrics/` | Berkas metrik resmi (JSON) |
| `LIHAT_HASIL/` | **Cadangan tanpa program**: laporan DOCX/PDF, gambar paper, peta |
| `setup_demo.bat`, `run_demo.bat`, `PAKET_cek_cepat.py`, `PAKET_uji_gui.py` | Pemasangan, menjalankan, dan pemeriksaan mandiri |

Catatan: `dataset/` mentah **tidak** disertakan (ukurannya ±1 GB dan tidak diperlukan untuk demo; aset demo sudah tersedia).