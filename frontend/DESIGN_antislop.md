# DESIGN.md: GUI ThermalSR, arah "panel instrumen"

Berkas ini adalah sumber arah tampilan GUI Streamlit (`frontend/app.py` +
`frontend/theme.css`). Referensi arah: `thermalsr_antislop` (dashboard Manus 2.0 lite
setelah audit antislop). Yang diambil adalah bahasanya, bukan berkasnya: aplikasi tetap
Streamlit dan tetap menjalankan inferensi PyTorch sungguhan.

## Design Read

> Dibaca sebagai: alat ukur untuk sidang TA (pembimbing dan penguji, diproyeksikan ke
> layar), bahasa visual panel instrumen lab, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

## Identitas

Bukan SaaS, tidak menjual apa pun. Yang dilihat penguji adalah satu scene Landsat, satu
checkpoint, satu angka PSNR. Karena itu komposisinya mengikuti panel instrumen.

- **Motif identitas:** indeks kanal `01` sampai `03` pada tab dan strip ramp termal tipis
  yang membentang di bawah tab aktif.
- **Satu titik fokus per layar:** angka PSNR acuan 40px di rail kiri. Semua elemen lain
  turun satu tingkat (ukuran, bobot, atau warna).
- **Bukan fokus:** dekorasi, ilustrasi, ikon.

## Dials

| Dial | Nilai | Alasan |
|---|---|---|
| ENERGY | 1 | Dibaca dari jarak proyektor; tanpa animasi, tanpa warna yang berteriak. |
| RHYTHM | 2 | Tiap tab berganti komposisi: tabel bacaan, dua kolom tabel, peta penuh. |
| MOTION | 1 | Hanya transisi hover dan fokus 120 ms. Tidak ada fade-up. |

## Palet (3 inti + 1 aksen)

| Token | Nilai | Peran |
|---|---|---|
| `--base` | `#0c0f13` | Latar. Panel instrumen dibaca di ruang redup; raster termal butuh kontras gelap. |
| `--surface` | `#12161c` | Permukaan panel dan rail. |
| `--line` | `#252c36` | Garis pemisah. |
| `--text` | `#e8e6e3` | Teks utama (15,4:1 pada `--base`). |
| `--muted` | `#a3adb8` | Teks sekunder (8,4:1 pada `--base`, 7,9:1 pada `--surface`). |
| `--accent` | `#f0a04b` | Satu-satunya aksen: PSNR acuan, tab aktif, tombol utama. |

Ramp termal (`#141033` sampai `#fff2d0`) **hanya** dipakai sebagai pengkodean data: heatmap,
legenda peta, dan strip di bawah tab. Ramp ini mengikuti `inferno` yang dipakai gambar
laporan, supaya warna di GUI dan di paper sama. Palet QC (valid, awan, cirrus, bayangan)
juga pengkodean kategori, bukan dekorasi.

Status ditulis sebagai kata (`Belum dihitung`, `Perlu validasi`, `Bobot acak, latih dulu`),
tidak pernah hanya lewat warna atau badge.

## Tipografi

- Keluarga: tumpukan font sistem (`system-ui` / Segoe UI). **Alasan:** laptop demo dipakai
  tanpa internet; font web berarti permintaan jaringan dan risiko gagal render saat sidang.
- Angka: `font-variant-numeric: tabular-nums`, mono untuk nilai bacaan dan path berkas.
- Skala: 12 / 12,5 / 13 / 13,5 / 14 / 15 / 20 / 26 / 40 px. Tidak ada teks di bawah 12px.
- Tidak ada label uppercase bertracking lebar. Judul bagian ditulis kalimat biasa.

## Bentuk, jarak, gerak

- Radius 4px (kontrol) dan 8px (panel). Tidak ada pill.
- Jarak kelipatan 4 (4, 8, 12, 16, 24, 32). Pemisah antarbagian memakai garis rambut.
- Target sentuh minimum 44px pada semua kontrol.
- Fokus keyboard: `outline: 2px solid var(--accent)` dengan offset 3px, tidak pernah dihapus.

## Larangan yang disepakati

- Tanpa ikon set dan tanpa emoji di antarmuka. Aksi ditulis sebagai kata: "Unduh PNG",
  "Render ulang peta", "Perluas".
- Tanpa badge kapsul, tanpa dot status dekoratif, tanpa kartu seragam untuk fakta.
- Tanpa em dash di teks antarmuka; rentang memakai "sampai".
- Tanpa angka tanpa sumber: setiap angka dibaca dari `results/metrics/*.json`,
  `configs/exp_001.yaml`, atau checkpoint, dan sumbernya ditulis di layar.

## Pemetaan ke Streamlit

| Komponen referensi | Implementasi di aplikasi ini |
|---|---|
| `.rail` (aside kiri 268px) | `st.sidebar` (272px), `.rail-head`, `.rail-block`, `.rail-value` |
| `.tabs` + `.ramp` | `st.tabs` diberi indeks `01..03`; ramp sebagai `background-image` di `[role="tablist"]` |
| `.reading-panel` / `.reading` | `render_readings()` di `app.py` (dl `reading-grid`, angka mono) |
| `.table-wrap` / tabel | `render_table()` dan tabel markdown yang ditata `.reading-table` |
| `.notice` | `render_notice()`; alert Streamlit ditata sebagai notice, bukan badge |
| `.button` / `.button-primary` | `st.button` (`type="primary"` untuk aksi utama) |
| `.dropzone` | `st.file_uploader` (garis putus-putus, permukaan panel) |

Tema dasar Streamlit (warna widget, dataframe, slider) dipasang lewat
`.streamlit/config.toml`; sisa lapisan visual ada di `frontend/theme.css`.

## Bukti terukur (Chrome headless, 1600 px dan breakpoint lain)

```
kontras  #a3adb8 / #0c0f13   8.44:1   PASS
         #e8e6e3 / #0c0f13  15.42:1   PASS
         #f0a04b / #12161c   8.50:1   PASS
         #a3adb8 / #12161c   7.97:1   PASS
overflow 1600/1280/1024/720/390  scrollWidth == innerWidth, 0 pelanggaran
tab      klik 01/02/03           aria-selected berpindah, isi panel ikut berubah
teks     em dash di badan       0
         emoji di badan          0
         badge/pill sisa         0
konsol   0 error di ketiga tab
```

## Yang belum, dan tidak diklaim selesai

1. **Bukan port React.** Berkas `thermalsr_antislop` adalah aplikasi Vite + React statis
   tanpa backend. Aplikasi ini tetap Streamlit karena inferensi, QC cloud mask, dan render
   mosaik berjalan di Python; yang dipindahkan adalah bahasa visualnya.
2. **Tanpa mode terang.** Alasan tertulis: raster termal dibaca di ruang redup dan
   diproyeksikan.
3. **Toolbar bawaan dataframe** (cari, unduh CSV, layar penuh) tetap ada karena berfungsi;
   ia bukan bagian bahasa visual dan hanya muncul saat kursor di atas tabel.