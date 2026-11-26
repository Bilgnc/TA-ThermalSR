# Panduan Kontribusi & Verifikasi

Dokumen ini punya dua pembaca: **pembimbing** yang memverifikasi kesesuaian kode
dengan persamaan pada paper rujukan, dan **penulis** yang melanjutkan penelitian.

---

## Bagian 1 — Untuk pembimbing: cara memverifikasi

### 1.1 Mulai dari mana

Repository ini privat dan diakses lewat undangan *collaborator*. Urutan baca yang
paling cepat:

| Urutan | Berkas | Yang diperiksa |
|---|---|---|
| 0 | `python scripts/verifikasi_cepat.py` | jalankan dulu: model + 30 patch, ±5 detik |
| 1 | `README.md` §5 | tabel pemetaan **14 butir** persamaan → fungsi kode (`path:baris`) |
| 2 | `backend/src/models/residual_thermal_sr.py` | arsitektur: residual block, `PixelShuffle`, kepala residual nol, batas koreksi |
| 3 | `backend/src/training/trainer.py` | loss L1 bermask (`_MaskedL1`) dan optimizer AdamW |
| 4 | `backend/src/evaluation/evaluator.py` | PSNR / SSIM / MAE yang menghormati mask |
| 5 | `configs/exp_004.yaml` | seluruh hyperparameter yang dilaporkan Bab III |
| 6 | `results/exp_004/analisis_bab4.json` | angka mentah yang menjadi sumber tabel Bab IV |
| 7 | `docs/DATASET.md` | isi dataset, hasil, dan keterbatasannya |
| 8 | `docs/decision_log.md` | alasan tiap keputusan metodologis (DEC-001…DEC-028) |

### 1.2 Apa yang dimaksud "verifikasi persamaan"

Yang perlu dicocokkan **bukan** kesamaan kata, melainkan kesamaan **operator**.
Contoh yang sudah dicocokkan:

| Persamaan di naskah | Kode | Baris |
|---|---|---|
| `T(K) = DN × 0,00341802 + 149,0` | `landsat_dn_to_celsius` | `preprocessing.py:20` |
| `y = D(x; k, s)` — degradasi bicubic 4× | `make_lr(hr, scale=4, mode="bicubic")` | `preprocessing.py:156` |
| `H(x) = ReLU(F(x) + x)` — residual block | `ResidualBlock.forward` | `residual_thermal_sr.py:47–50` |
| `Z = PixelShuffle₄(Conv₃ₓ₃(F))` | `nn.PixelShuffle(upscale_factor)` | `residual_thermal_sr.py:89–93` |
| `θ₀ = 0` — kepala residual nol | `nn.init.zeros_(self.residual_head.weight)` | `residual_thermal_sr.py:100–101` |
| `H = clamp(Bicubic↑(y) + α·tanh(c), 0, 1)`, α = 0,06 | `residual = residual_scale * torch.tanh(raw)` | `residual_thermal_sr.py:127–138` |
| `L = Σ\|ŷ−y\|·M / ΣM` | `_MaskedL1.forward` | `trainer.py:57` |
| `PSNR = 10·log₁₀(1/MSE)` | `calculate_metrics` | `evaluator.py:8` |

Tiga hal yang paling sering jadi pertanyaan:

1. **`PixelShuffle` tidak langsung menghasilkan 1 kanal.** Ia menghasilkan 64 kanal
   @256×256; kepala residual yang memadatkannya menjadi 1 kanal suhu. Deskripsi
   populer ESPCN sering menyederhanakan langkah ini; kode dan README §5.1 tidak.
2. **Ada `α · tanh` yang membatasi koreksi** menjadi ±0,06 (±6 °C pada skala
   normalisasi 100 °C). Ini bukan penjumlahan residual biasa; tanpa batas ini model
   bisa menghasilkan lonjakan suhu yang tidak fisik.
3. **`PixelShuffle` dijalankan SEBELUM kepala residual**, sehingga kepala bekerja
   pada resolusi 256×256. Urutan ini berbeda dari ESPCN asli yang menaruh
   `PixelShuffle` paling akhir.

### 1.3 Cara memberi komentar

Komentar **paling berguna** diletakkan langsung pada baris kode, bukan di issue
terpisah: buka berkas → klik nomor baris → *Add a comment*. Dengan begitu penulis
tahu persis bagian mana yang dimaksud.

Bila menemukan ketidaksesuaian, format yang membantu:

```
Persamaan (3.4) di naskah: <tulis persamaannya>
Kode di <berkas>:<baris>: <tulis yang sebenarnya>
Selisih: <apa yang berbeda>
```

### 1.4 Yang TIDAK perlu diperiksa ulang

Beberapa hal sudah diverifikasi otomatis dan tidak perlu dihitung manual:

- **Angka Bab IV** — 21 nilai dicocokkan otomatis ke `analisis_bab4.json`.
- **Gambar Bab III** — teksnya dibaca dari config & checkpoint, dijaga
  `tests/test_figure_text_parity.py`.
- **348 unit test** — dijalankan pada setiap perubahan (lihat §2.4).

### 1.5 Yang perlu diketahui sebelum menilai hasil

| Hal | Status |
|---|---|
| Band `QA_PIXEL` | **tidak tersedia** pada dataset → mask berbasis rentang suhu 250–345 K, bukan deteksi awan |
| NDVI | **tidak dipakai** sebagai masukan (nilai di luar [−1, 1]; resolusinya = target) |
| Mosaik seluruh Pulau Jawa | **tidak dihasilkan** — cakupan Jawa Tengah hanya 10–13 % |
| Degradasi | **sintetik** (bicubic 4×), bukan degradasi sensor TIRS |
| Resolusi termal asli | ±100 m — SR 4× tidak menciptakan informasi di bawah resolusi itu |
| Seed | satu (42) — selisih < ±0,5 dB belum layak disebut signifikan |

Semua keterbatasan ini dinyatakan terbuka di Bab III §3.11 dan Bab IV §4.9.5.

---

## Bagian 2 — Untuk penulis: aturan kerja

### 2.1 Jangan mengubah protokol evaluasi tanpa keputusan tertulis

Ini yang membuat angka dapat dibandingkan. Yang **tidak boleh** diubah diam-diam:

| Butir | Nilai terkunci | Berkas |
|---|---|---|
| Rentang normalisasi | −10 … 90 °C | `configs/exp_004.yaml` |
| Degradasi LR | bicubic 4×, `order=3` + anti-aliasing | `preprocessing.py:156` |
| Split | spasial per provinsi (1.232 / 324 / 904) | `dataset/splits/ee_256_split.json` |
| Ambang valid patch | ≥ 90 % | `configs/exp_004.yaml` |
| Metrik | hanya piksel valid, `data_range=1.0` | `evaluator.py` |

Bila perlu berubah, catat di `docs/decision_log.md` sebagai DEC baru, lalu
perbarui `docs/ANGKA_RESMI.md`.

### 2.2 Jangan mencampur angka dataset lama

Angka dataset lama (Landsat 9, patch 96, PSNR 60,046 dB) **hanya** boleh muncul
sebagai catatan sejarah, bukan sebagai hasil. Dokumen yang memuatnya sudah diberi
label `_ARSIP_`.

### 2.3 Yang tidak boleh masuk git

`dataset/`, `outputs/`, `results/` (kecuali `results/exp_*/`), `demo_bundle/`,
`.env`, berkas `*.pth`, `*.tif`, dan apa pun > 3 MB. Semua sudah ada di
`.gitignore` — jangan dipaksa dengan `git add -f`.

### 2.4 Sebelum commit

```bash
pytest -q                      # harus 348 passed pada mesin lengkap
                               # 313 passed, 35 skipped pada salinan publikasi
python backend/scripts/make_architecture_diagram.py   # regenerasi Gambar 3.1
python backend/scripts/make_pipeline_diagram.py \
    --gambar-naskah Obsidian/10_Paper/gambar/gambar_3_2_pipeline.png
```

Bila mengubah angka di `results/exp_004/`, perbarui **sekaligus**:
`docs/ANGKA_RESMI.md` dan `results/exp_004/analisis_bab4.json`.

### 2.5 Menyinkronkan ke repository publikasi

Repository ini (`G:/TA/Anthel`) adalah tempat kerja; versi yang dibagikan ke
pembimbing ada di `G:/TA/Anthel-publikasi`. Sinkronkan dengan:

```bash
cd G:/TA/Anthel-publikasi
python tools/sync_dari_proyek.py --source G:/TA/Anthel --prune
git add -A && git commit -m "..." && git push
```

Skrip itu menyalin kode, config, tes, dokumen, angka resmi, dan gambar — tanpa
dataset, checkpoint, atau berkas > 3 MB. Flag `--prune` menghapus berkas staging
yang sudah tidak ada di sumber.

### 2.6 Gaya commit

Satu baris ringkas (≤ 72 karakter), lalu penjelasan **mengapa** di badan pesan —
bukan mengulang apa yang terlihat di diff. Contoh yang dipakai di repo ini:

```
Tahap 9b: Gambar 3.1 dan 3.2 diregenerasi sesuai pipeline dataset EE

Masalah: dua gambar Bab III yang tercetak di naskah menggambarkan dataset LAMA.
- Gambar 3.1: 'checkpoint terbaik (epoch 44)' dari checkpoints_qa, ...
```

---

## Lisensi

Kode berlisensi **MIT** (lihat `LICENSE`, teks verbatim tanpa modifikasi). Batas
cakupannya — termasuk penegasan bahwa data Landsat dan PDF pihak ketiga
**tidak** tercakup lisensi perangkat lunak ini — ada di `NOTICE.md`.
