# Audit Menyeluruh Proyek — 2026-11-25

**Objek:** `G:\TA\Anthel` (repo kerja) dan `G:\TA\Anthel-publikasi` (repo GitHub)
**Metode:** pemeriksaan struktur, rujukan silang antar-berkas, eksekusi `pytest`, verifikasi angka terhadap artefak JSON, dan pemeriksaan klaim naskah terhadap kode.
**Status angka resmi:** dataset EE, `exp_004`, 904 patch uji — PSNR **55,579 dB** vs bicubic **54,067 dB**.

---

## Status pelaksanaan

| Tahap | Isi | Status |
|---|---|---|
| 1 | `docs/ANGKA_RESMI.md` → versi dataset EE; dua versi lama diarsipkan | ✅ 2026-11-25 |
| 2 | Pindahkan `TA_Meet/` (8,4 GB) + `dataset_backup*.tar` (7,6 GB) keluar repo | ✅ 2026-11-25 |
| 3 | Bersihkan sampah root (`'`, `Untitled*`, `Welcome to Engram.md`, log graphify, `.qodo/`) | ✅ 2026-11-25 |
| 4 | GUI resmi = `app_hasil_ee.py` (exp_004); `app.py` ditandai LEGACY | ✅ 2026-11-25 |
| 9b | **Regenerasi Gambar 3.1 dan 3.2 agar sesuai pipeline dataset EE** | ✅ 2026-11-25 |
| 5 | **Arsipkan 36 skrip mati + 12 config duplikat; tulis indeks 45 skrip** | ✅ 2026-11-25 |
| 11 | `backend/scripts/README.md` (indeks lengkap) + README repo kerja ditulis ulang | ✅ 2026-11-25 |
| 6 | **`LICENSE` (MIT), `CONTRIBUTING.md`, `CITATION.cff`, `.env.example`; `.env` masuk `.gitignore`** | ✅ 2026-11-25 |
| 7 | **`requirements.txt` diperbaiki; `pytest.ini` bersih; `python_requires` 3.10; tes penjaga paritas** | ✅ 2026-11-25 |
| 8 | **CI GitHub Actions; menemukan & memperbaiki bug portabilitas Linux** | ✅ 2026-11-25 |
| 10 | **Label ARSIP pada 13 dokumen lama; Status Dashboard diperbaiki** | ✅ 2026-11-25 |
| 12 | **Pengulangan 3 seed: 55,583 ± 0,006 dB; keunggulan terbukti stabil** | ✅ 2026-11-26 |
| C3, C5, C6, C8, C10 | **Angka resmi ter-versi; indeks 28 keputusan; tabel CSV; Daftar Isi bertingkat; nilai p di abstrak** | ✅ 2026-11-26 |
| A16–A21, B9, B13 | **`.gitattributes`, checkpoint ditata, alat vault dipindah, `reproduce.sh`, `CHANGELOG.md`** | ✅ 2026-11-26 |

### Penutupan temuan kecil (2026-11-26)

Temuan RENDAH/SEDANG yang tersisa ditutup sekaligus. Yang **tidak** dikerjakan tetap
empat hal dan sengaja dibiarkan: tangkapan layar Gambar 4.4 (perlu GUI berjalan di
layar), ekspor PDF (nomor halaman baru ada setelahnya), nama pembimbing (menunggu
data dari penulis), dan `demo_bundle/` di `verify_after_agent.sh` (menunggu keputusan).

| Temuan | Tindakan |
|---|---|
| **A16** `.gitattributes` 1 baris | Ditulis ulang: normalisasi LF, `*.bat` tetap CRLF, penanda biner untuk `.npz/.npy/.pth/.png/.pdf/.docx/.tif/...`. Repository kerja dinormalisasi sekali (`git add --renormalize`), sehingga peringatan CRLF berhenti. Repo kerja tanpa remote, jadi commit normalisasi tidak terlihat pembimbing. |
| **A17** 30 skrip tanpa rujukan | Sudah ditutup tahap 5 (36 skrip diarsipkan, indeks 47 skrip). |
| **A18** 28 direktori checkpoint | 10 direktori percobaan gagal dipindah ke `outputs/checkpoints/_arsip_20261126/`; ditulis `outputs/checkpoints/README.md` yang memetakan **mana yang resmi** dan menjelaskan bahwa `best_model.pth` di root adalah model lama exp_001 (dipakai `frontend/app.py` LEGACY). |
| **A19** 2 alat Obsidian di `scripts/` | Dipindah ke `tools/`; rujukan di `Obsidian/00_Index/Peta Kode (Graphify).md` diperbarui. `scripts/` kini hanya berisi skrip pipeline dan pemeriksaan repo. |
| **A20** `start_hasil.bat` menyebut exp_002/exp_003 | Komentar kepala diperbaiki: model resmi exp_004, exp_002/003 hanya untuk pembahasan ukuran patch. |
| **A21** dokumen permohonan re-export | Sudah berlabel "DOKUMEN HISTORIS" pada tahap 10. |
| **B9** tidak ada skrip reproduksi sekali jalan | `scripts/reproduce.sh`: praproses → latih → evaluasi → analisis → CSV → **pemeriksaan angka**, dengan mode `--dari-evaluasi` dan `--cek`. Diuji sungguhan: `--dari-evaluasi` menghasilkan 55,579 / 54,067 / +1,513 dan menyatakan **COCOK**. |
| **B13** tidak ada CHANGELOG | `CHANGELOG.md` mencatat perubahan angka (60,046 → 55,579 dB) beserta sebabnya, per tanggal kerja. |
| **C3** angka resmi tidak ter-versi | `.gitignore` diubah: `results/*` diabaikan **kecuali** `results/exp_004/*.json|*.npz|*.csv`. Kini `analisis_bab4.json` punya riwayat git, sementara gambar dan dokumen tetap di luar. |
| **C5** 28 keputusan tanpa indeks | Tabel indeks di kepala `docs/decision_log.md`, dibangun dari isi. **Temuan susulan:** DEC-013 ternyata berada setelah DEC-016 (salah urutan) — dipindah. Dijaga 4 tes. |
| **C6** tidak ada tabel mesin-terbaca | `backend/scripts/ekspor_tabel_csv.py` → `tabel_4_1`…`tabel_4_5.csv`. Dijaga `tests/test_tabel_csv.py` (8 tes) yang membandingkan setiap sel dengan JSON — karena CSV yang tidak diregenerasi lebih berbahaya daripada tidak ada CSV. |
| **C8** Daftar Isi satu paragraf | Daftar Isi bertingkat: 10 bagian awal, 44 subbab level-2, 44 level-3, dibangun dari heading. Kolom Halaman tetap `…` karena nomor halaman baru ada setelah ekspor PDF (pekerjaan terpisah). |
| **C10** abstrak tanpa nilai p | Abstrak ID dan EN menyebut `p = 1,5×10⁻¹⁴⁹` dan hasil tiga seed (55,583 ± 0,006 dB). |

#### Temuan baru saat mengerjakan penutupan ini

1. **DEC-013 salah urutan** — tidak terlihat saat membaca, tertangkap tes indeks.
2. **`--seed` penjaga butuh urutan pemeriksaan** (sudah dicatat pada tahap 12).
3. **`git add --renormalize` gagal** karena satu berkas terhapus masih tercatat di indeks
   (`backend/scripts/_vdsr_recipe_test.py`, diarsipkan tahap 5). Perlu `git add -A` lebih dulu.
4. **CSV tidak ikut tersinkron** ke repo publikasi karena daftar putih `sync_dari_proyek.py`
   memuat JSON/NPZ tetapi belum CSV — tes `test_tabel_csv` di sana gagal 8 kali sampai
   CSV ditambahkan ke daftar. Persis fungsi tes: menangkap artefak yang tertinggal.

#### Verifikasi

| Cek | Hasil |
|---|---|
| `pytest` repo kerja | 336 → **348 passed** |
| `pytest` salinan publikasi | **313 passed, 35 skipped** |
| `scripts/reproduce.sh --dari-evaluasi` | 55,579 / 54,067 / **+1,513** · COCOK |
| `verify_after_agent.sh` | **OK** |
| `docs/decision_log.md` | 28 keputusan, urut, semua beralasan |
| CSV vs JSON | 5 berkas, semua sel cocok |
| DOCX | 626 blok · 27 tabel · 6 gambar · 3,0 MB |

### Tahap 12 — pengulangan tiga seed

Pertanyaan yang dijawab: apakah keunggulan **+1,51 dB** adalah sifat model, atau
kebetulan satu undian inisialisasi? Sebelumnya seluruh angka berasal dari **satu seed
(42)**, dan itu disebut sendiri sebagai keterbatasan di §4.9.5 butir 6.

#### Prasyarat: skrip latih tidak punya opsi `--seed`

`backend/scripts/train_exp_001.py` hanya membaca `seed` dari config. Menambah opsi itu
ternyata membuka risiko yang lebih besar daripada manfaatnya: `--seed 43` tanpa
`--checkpoint-dir` akan menulis `best_model.pth` ke folder run utama dan **menghapus
hasil resmi exp_004** (epoch 19, PSNR 55,579 dB) — tepat yang dilarang AGENTS.md
butir 4.

Karena itu `--seed` ditambahkan **bersama penjaganya**: tanpa `--checkpoint-dir`,
skrip keluar dengan kode 2 dan menyarankan folder `exp_004_s<N>`. Dijaga
`tests/test_multi_seed_guard.py` (3 tes).

Penjaga itu sempat **tidak berfungsi** dan ketahuan dari tesnya sendiri: ditaruh
setelah pengaman uji-cepat, sehingga `--epochs 1` memicu pengaman lain lebih dulu
("folder checkpoint sudah berisi best_model.pth") dan pesan yang keluar bukan pesan
penjaga seed. Setelah dipindah ke sebelum pengaman itu, tes menangkap pesan yang benar.

#### Hasil

| Seed | Epoch terbaik | PSNR | Δ vs bicubic | SSIM | MAE (°C) | Menang |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 19 | 55,579 | +1,513 | 0,9904 | 0,1686 | 100 % |
| 43 | 10 | 55,580 | +1,513 | 0,9904 | 0,1683 | 100 % |
| 44 | 15 | 55,590 | +1,523 | 0,9904 | 0,1681 | 100 % |
| **Rerata** | — | **55,583** | **+1,516** | **0,9904** | **0,1683** | **100 %** |
| **Std (ddof=1)** | — | **0,006** | **0,006** | **0,00002** | **0,0002** | **0** |

Rentang antar-seed **0,010 dB**; delta terendah **+1,513 dB**. Ketiga checkpoint
berbeda (SHA-256 berbeda; epoch terbaik 19/10/15), jadi seed benar-benar berpengaruh —
hasilnya identik karena modelnya memang stabil, bukan karena seed diabaikan.

Dua hal yang dijaga secara sadar:

1. **Seed 42 tetap jadi angka resmi**, meski seed 44 kebetulan tertinggi (55,590).
   Memilih seed terbaik sesudah melihat hasil adalah cara halus membesar-besarkan
   angka; alasan itu ditulis di naskah §4.9.7 supaya terbaca penguji.
2. **Yang tidak diklaim tetap tidak diklaim.** Pembanding (ESPCN/VDSR/EDSR) masih
   satu seed, jadi selisih antar-arsitektur masih mengandung ketidakpastian seed
   masing-masing. §4.9.5 butir 6 dan Bab V butir 5 diperbarui: dari "satu seed"
   menjadi "seed tunggal pada pembanding".

#### Reproduksibilitas ikut diperiksa

Seed 42 dievaluasi **ulang** ke berkas baru (`eval_test_s42.json`) — bukan menimpa
`eval_test.json` resmi. Hasilnya **+1,5125 dB**, identik dengan angka resmi (+1,513).
Itu sekaligus bukti evaluasi deterministik pada mesin yang sama.

#### Perubahan pendukung

| Berkas | Perubahan |
|---|---|
| `backend/scripts/train_exp_001.py` | opsi `--seed` + penjaga wajib `--checkpoint-dir` |
| `backend/scripts/evaluate_ee_patches.py` | opsi `--dump-per-patch` (metrik per patch → npz) |
| `backend/scripts/analisis_multi_seed.py` | **baru** — agregasi rerata/std/rentang → `multi_seed.json` |
| `tests/test_multi_seed_guard.py` | **baru** — 3 tes penjaga penimpaan |
| `tests/test_multi_seed_report.py` | **baru** — 4 tes: angka dokumen & naskah harus sama dengan artefak |
| `docs/hasil_multi_seed_20261126.md` | **baru** — laporan lengkap + yang tidak diklaim |
| naskah §4.9.7 + Tabel 4.8 | **baru** — ketahanan terhadap seed |
| naskah §4.9.5, §4.9.6, §4.11, §5.1, §5.3 | diperbarui agar klaim sesuai hasil baru |
| `Obsidian/09_Results/ANGKA RESMI.md`, `docs/ANGKA_RESMI.md` | blok multi-seed |
| 4 catatan `08_Experiments/*exp_004_20261126*` | diberi penanda "pengulangan seed, bukan angka utama" |

#### Kesalahan yang terjadi saat pengerjaan

- Menyisipkan blok naskah dengan titik desimal (`55.583`) padahal naskah memakai koma;
  diperbaiki dengan daftar penggantian eksplisit agar nomor bagian (`4.9.7`, `Tabel 4.2`)
  tidak ikut berubah.
- Versi pertama blok ANGKA RESMI memakai `replace('.', ',')` pada seluruh teks,
  sehingga `multi_seed.json` menjadi `multi_seed,json` dan titik akhir kalimat menjadi
  koma. Ditulis ulang dengan pemformatan angka eksplisit.
- Waktu/epoch seed 44 sempat ditulis 345 s / epoch 20 dari ingatan; log menunjukkan
  **334,5 s / epoch 25**. Dikoreksi setelah membaca log.

| C9 + susulan | **Subbab 2.8–2.10 dipindahkan ke naskah final; Tabel 2.1 & 2.2 ditambahkan** | ✅ 2026-11-25 |
| C10 | **Sitasi [24]–[26] (RCAN, SwinIR, SRGAN) ditambahkan; tes penjaga sitasi** | ✅ 2026-11-25 |

### Temuan C10 — model disebut tanpa nomor sitasi, dan penjaganya

§2.2.3, §2.3.5, §2.3.6, dan §2.3.7 menyebut **RCAN, SwinIR, SRGAN** tanpa nomor
sitasi — begitu juga §1.1 butir 8, §3.7, dan §5.3. Padahal draf Bab II sudah memuat
ketiganya sebagai [24]–[26]. Akibatnya tiga karya yang dibahas cukup panjang berdiri
tanpa rujukan, dan itu justru bagian yang paling mudah ditanyakan penguji.

#### Verifikasi DOI lebih dulu

Daftar Pustaka naskah menyatakan *"Seluruh DOI di atas telah diverifikasi melalui
Crossref API"*. Menambah tiga entri tanpa memeriksanya akan membuat pernyataan itu
tidak benar. Ketiganya diperiksa ke Crossref, lalu **seluruh 25 DOI** diperiksa ulang
sekaligus (entri [1] memakai arXiv, bukan DOI):

| Entri | DOI | Crossref: judul · venue · tahun | Sitasi |
|---|---|---|---:|
| [24] RCAN | `10.1007/978-3-030-01234-2_18` | Image Super-Resolution Using Very Deep Residual Channel Attention Networks · LNCS · 2018 | 4.349 |
| [25] SwinIR | `10.1109/iccvw54120.2021.00210` | SwinIR: Image Restoration Using Swin Transformer · ICCVW · 2021 | 4.888 |
| [26] SRGAN | `10.1109/cvpr.2017.19` | Photo-Realistic Single Image SR Using a GAN · CVPR · 2017 | 9.334 |

Hasil: **25/25 DOI resolve**, tidak ada yang gagal. Pemetaan sitasi di Tabel 2.1
yang baru juga diperiksa terhadap judul sebenarnya — mis. [12] memang Alparone &
Garzelli 2024 yang judulnya memuat kata *Hypersharpening*, bukan [8] (Fisher 2004,
klasik tetapi berbeda pendekatan).

#### Sembilan tempat yang disitasi

| Lokasi | Sebelum | Sesudah |
|---|---|---|
| §1.1 butir 8 | `(mis. SwinIR)` | `(mis. SwinIR [25])` |
| §2.2.3 | `EDSR [3], RCAN, sampai SwinIR` | `EDSR [3], RCAN [24], sampai SwinIR [25]` |
| §2.3.5 | `RCAN memperkenalkan` | `RCAN [24] memperkenalkan` |
| §2.3.6 | `SwinIR memakai` | `SwinIR [25] memakai` |
| §2.3.7 | `SRGAN menambahkan` | `SRGAN [26] menambahkan` |
| §3.7 alasan L1 | `(EDSR, RCAN, SRGAN)` | `(EDSR [3], RCAN [24], SRGAN [26])` |
| §5.3 usulan | `(RCAN)` | `(RCAN [24])` |

Daftar Pustaka: 23 → **26** entri. Catatan "seluruh DOI terverifikasi Crossref"
dipindah ke akhir daftar (sempat terselip di antara [23] dan [24]).

#### Penjaga baru: `tests/test_paper_citations.py`

Kesalahan ini tidak terlihat saat membaca dan tidak tertangkap tes gambar, jadi
dibuat 8 tes:

1. setiap `[n]` yang disitasi ada di Daftar Pustaka
2. setiap entri Daftar Pustaka benar-benar disitasi (menangkap bagian yang hilang)
3. nomor entri berurutan tanpa lompat
4. sebutan **pertama** tiap arsitektur disertai nomor sitasinya
5. setiap DOI berformat benar dan berada di dalam backtick
6. setiap rujukan silang `§x.y` bertujuan ada
7. setiap `DEC-nnn` yang dirujuk ada di `docs/decision_log.md`
8. entri Daftar Pustaka dipisah baris kosong (lihat temuan di bawah)

**Tes nomor 4 sempat salah dan itu terbukti.** Versi pertamanya mencari
`RCAN ... [24]` di seluruh dokumen, sehingga saat bug lama disimulasikan (nomor
dihapus dari §2.2.3) tes tetap **lolos** — karena `RCAN [24]` masih muncul di §5.3.
Setelah diperbaiki menjadi *sebutan pertama* + jendela 250 karakter, tes menangkap
tepat dua sitasi yang dihapus. Tanpa simulasi itu, tes yang lemah akan lolos dan
memberi rasa aman yang salah.

Dua penyesuaian cakupan, keduanya dengan alasan: pemindaian dimulai dari **Bab II**
(abstrak dan rumusan masalah menyebut model sebagai objek pembanding —
"mengungguli EDSR, VDSR, dan ESPCN" — yang memang tidak perlu sitasi di tempat),
dan tes 5 membaca DOI hanya di blok Daftar Pustaka.

#### Temuan susulan: [25] dan [26] hilang dari DOCX

Ekspor DOCX pertama setelah sitasi ditambahkan hanya memuat **24 entri**, bukan 26.
Penyebabnya bukan penulisan sitasi, melainkan format: entri [24], [25], dan [26]
saya tulis berurutan tanpa baris kosong, sementara [1]–[23] dipisah baris kosong.
Markdown menggabungkan baris berurutan menjadi satu paragraf, sehingga [25] dan [26]
tertelan ke dalam paragraf [24] dan tidak muncul sebagai entri tersendiri.

Diperbaiki dengan menyisipkan baris kosong antar-entri; DOCX kembali memuat 26 entri.
Tes nomor 8 di atas menjaga **penyebabnya** (baris kosong), bukan gejalanya di DOCX —
karena berkas DOCX tidak dilacak git, sedangkan markdown-nya dilacak.

#### Verifikasi

| Cek | Hasil |
|---|---|
| DOI resolve ke Crossref | **25/25** |
| Entri Daftar Pustaka | 23 → **26** |
| Sitasi menganggur / hilang | **0 / 0** |
| `pytest` repo kerja | 321 → **329 passed** |
| `pytest` salinan publikasi | **295 passed, 34 skipped** |
| DOCX | 594 blok · 26 entri · 26 tabel · 6 gambar · 3,0 MB |
| Naskah (total) | **2.043 baris · 15.942 kata** · 26 rujukan · Bab II 10 subbab · 14 tabel |
| `tests/test_paper_citations.py` di salinan publikasi | ikut tersinkron (perlu ditambahkan ke daftar putih `sync_dari_proyek.py`) |

### Temuan C9 ditutup — Bab II kini 10 subbab

Temuan **C9** pada audit awal ("tidak ada tabel perbandingan penelitian") ternyata
keliru dirumuskan. Tabelnya **sudah ada** di `Laporan TA - Bab II Landasan Teori.md`,
hanya **belum dipindahkan** ke naskah final. Diagnosis yang benar: bukan "belum
ditulis", melainkan "belum dipindahkan".

Bab II di naskah final sebelumnya 7 subbab (2.1–2.7); draf punya 10. Selisihnya
2.8, 2.9, 2.10 — dan itu justru bagian yang menjawab "apa bedanya penelitian ini
dengan yang sudah ada", yang biasanya ditanyakan penguji.

#### Yang dipindahkan, dan mengapa tidak disalin apa adanya

| Draf | Naskah final | Perubahan |
|---|---|---|
| 2.8 Penelitian Terkait di Indonesia (11 baris) | **2.8 Penelitian Terkait: Keluarga Pendekatan Peningkatan Resolusi Termal** | **ditulis ulang total** — lihat alasan di bawah |
| 2.9 Posisi Penelitian (29 baris) | 2.9 Posisi Penelitian: Celah dan Kebaruan | Tabel 2.1 → **Tabel 2.2**; data disesuaikan; ditambah pernyataan keterbatasan |
| 2.10 Kerangka Pemikiran (39 baris) | 2.10 Kerangka Pemikiran | tabel 7 tahap; rujukan ERA5 dikoreksi |

**2.8 tidak bisa disalin.** §1.1(c) sudah bercerita per-penelitian (Lamongan [18],
Jawa Timur [16], Jakarta [17], Surabaya [21], Jawa selatan [20], emisivitas [19],
multitemporal [23], fusi sensor [15]). Menyalin draf akan menghasilkan dua bagian
yang isinya sama dengan kata berbeda — kesan mengisi halaman. Karena itu 2.8 ditulis
sebagai **taksonomi delapan keluarga pendekatan** (interpolasi klasik, *downscaling*
statistik, fusi dua sensor, *hypersharpening*, SR multi-citra, SR *single-image*
kamera, generatif/difusi, dan penelitian ini), masing-masing dengan **syarat data**
dan **keterbatasan untuk kasus ini**. Sudut pandangnya berbeda: §1.1(c) menjawab
"siapa mengerjakan apa", 2.8 menjawab "pendekatan mana yang layak dan mengapa".

Tabel 2.1 juga memuat satu baris yang berguna untuk pembahasan: pendekatan generatif
[14] berisiko menghasilkan detail yang tidak ada. Untuk keluaran berupa **nilai suhu**,
piksel yang tampak tajam tetapi salah nilainya lebih berbahaya daripada piksel yang
jujur tetap kabur — inilah alasan metrik yang dipilih adalah PSNR/SSIM/MAE, bukan
metrik persepsi.

#### Penyesuaian dataset pada 2.9

| Draf (dataset lama) | Naskah final (dataset EE) |
|---|---|
| `Landsat 9 ST_B10` | **`Landsat 8 ST_B10`** |
| Mask `QA_PIXEL`, ambang patch **≥80 %** | Mask **rentang fisik 250–345 K**, ambang **≥90 %** |
| — | Ditambah paragraf yang **menyatakan terbuka** bahwa mask ini bukan yang terkuat di antara keluarga di Tabel 2.1, dan klaim "bebas awan" tidak dibuat |

Butir terakhir itu penting. Draf 2.9 menyebut "masking QA_PIXEL yang eksplisit" sebagai
bagian kebaruan — padahal dataset EE **tidak punya** band `QA_PIXEL`. Bila disalin apa
adanya, naskah akan mengklaim sesuatu yang tidak dimilikinya, dan itu jenis kesalahan
yang paling merugikan saat sidang. Karena itu kebaruan dirumuskan ulang sebagai
**terapan dan metodologis** (domain band termal tunggal, split spasial, metrik bermask,
pelaporan kasus terburuk–median–terbaik), bukan penemuan arsitektur.

#### Temuan susulan: naskah mengutip keputusan yang tidak ada

Saat menulis 2.10 saya menyalin rujukan draf "ERA5 dikecualikan — DEC-021" dan
memeriksanya ke `docs/decision_log.md`. Hasilnya:

> **DEC-021** = *Dataset & Program Pengambilan Data Disiapkan Minggu 1–8 November*

Bukan tentang ERA5 sama sekali. Keputusan yang benar-benar mengatur ERA5 adalah
**DEC-006**, dan statusnya masih:

> `Decision: NOT IMPLEMENTED YET` · `Status: BLOCKED - awaiting supervisor decision`

Jadi ada dua cacat sekaligus: naskah menunjuk nomor yang salah, **dan** keputusan yang
dirujuk masih berstatus BLOCKED padahal praktiknya sudah berjalan (ERA5 tidak dipakai
di exp_002/003/004). Rujukan yang salah ini muncul **3 kali** di naskah (§1.1, §2.10,
§3.3.2) — artinya sudah ada sejak versi sebelum 2.8–2.10.

Perbaikan: dibuat **DEC-028** yang mencatat keputusan sebenarnya, dengan alasan yang
dapat dipertahankan — ERA5-Land ±0,1° (±11 km) berbanding target 30 m adalah selisih
±370×, dan satu nilai ERA5 mencakup ±11 km sehingga praktis **konstan di dalam satu
patch 256²** (±7,7 km); kanal semacam itu tidak membawa variasi spasial di dalam patch.
DEC-028 juga menandai `Supersedes: DEC-006`. Ketiga rujukan di naskah diperbaiki ke
DEC-028.

Bukti yang dicantumkan di DEC-028 diverifikasi ke berkas: `configs/exp_004.yaml`
memuat `use_era5_aux: false` dan `use_ndvi_aux: false` — bukan `in_channels: 1`
(kunci itu tidak ada di config; saya sempat menuliskannya dan mengoreksinya setelah
memeriksa berkasnya).

#### Verifikasi

| Cek | Hasil |
|---|---|
| Subbab Bab II | **10** (2.1–2.10) |
| Sitasi Bab II | [1]–[23] semuanya ada di Daftar Pustaka; tidak ada entri menganggur |
| Rujukan silang §x.y di 2.8–2.10 | 21 rujukan, **semua tujuan ada** |
| Istilah dataset lama di 2.8–2.10 | `Landsat 9` 0 · `24.593` 0 · `60,05` 0 · `patch 96` 0 |
| `QA_PIXEL` di Bab II | 6 kemunculan, **semuanya pernyataan bahwa band itu tidak tersedia** |
| Tabel berlabel | 12 → **14** (Tabel 2.1, 2.2) |
| Daftar Tabel vs badan | **14 = 14** |
| Daftar Isi | `BAB II (2.1–2.10)` |
| DOCX | 599 paragraf · 26 tabel · 6 gambar · 8 Heading 1 · 3,0 MB |
| `pytest` | **321 passed** |

Naskah kini **2.030 baris, 15.845 kata** — bertambah **110 baris / 1.206 kata**
(sebelumnya 1.920 baris, 14.639 kata).

#### Catatan yang belum ditindaklanjuti

§2.3.5, §2.3.6, dan §2.3.7 menyebut **RCAN, SwinIR, dan SRGAN** tanpa nomor sitasi — begitu
juga §2.3 pembuka. Padahal draf Bab II sudah memuat ketiganya sebagai [24] (RCAN, Zhang
dkk. 2018), [25] (SwinIR, Liang dkk. 2021), dan [26] (SRGAN, Ledig dkk. 2017). Menambahkannya berarti
Daftar Pustaka tumbuh 23 → 26 dan angka "23 rujukan" yang disebut di Status Dashboard,
`Paper Outline`, dan `START_HERE.md` harus ikut diperbarui. **Belum dikerjakan** karena
di luar lingkup 2.8–2.10; dicatat sebagai temuan.

### Tahap 10 — label ARSIP, dan dua temuan susulan

Tujuannya mencegah salah buka: dokumen lama memuat PSNR **60,046 dB** (Landsat 9,
24.593 patch validasi) yang tidak sama dengan angka yang dilaporkan sekarang
(**55,579 dB**, dataset EE, 904 patch uji). Berkas **tidak dihapus** — hanya ditandai
dengan callout di bawah judul, dan field `status:` di frontmatter diubah.

| Dokumen | Label |
|---|---|
| `Laporan TA - Bab I Pendahuluan` | ARSIP — dataset lama |
| `Laporan TA - Bab III Metodologi` | ARSIP — dataset lama |
| `Laporan TA - Bab IV Hasil dan Pembahasan` | ARSIP — dataset lama |
| `Laporan TA - Bab V Kesimpulan` | ARSIP — dataset lama |
| `Laporan TA - Bab I-IV` | ARSIP — dataset lama |
| `Laporan TA - Bab I-V` | ARSIP — dataset lama |
| `Laporan Program - Arsitektur & Pipeline` | ARSIP — dataset lama |
| `Laporan Progres - 2026-10-26` | ARSIP — rencana/dataset lama |
| `Paper Outline` | ARSIP — rencana/dataset lama |
| `06_Experiments/Report_TA_Skripsi` | ARSIP — draf 2026-10-03 |
| `08_Experiments/Perbandingan Model Bab IV` | ARSIP — protokol subsampling 26.256 patch |
| `09_Results/Hasil Dataset Bicubic 2026-10-29` | ARSIP — protokol DN-only |
| `09_Results/Protokol Lama vs Baru` | catatan sejarah protokol (bukan ARSIP) |
| `10_Paper/Audit Eksternal fable5` | catatan: mengaudit dokumen yang kini ARSIP |
| `Laporan TA - Bab II Landasan Teori` | **DRAF SUMBER** — lihat temuan (b) |

Dokumen yang **tidak** diberi label karena memang berlaku: `Laporan TA - LENGKAP
(Dataset EE)`, `Revisi Bab III (Dataset EE)`, `Bab IV (Dataset EE)`, `ANGKA RESMI`,
`Results Log`, dan audit 2026-11-25 ini.

#### (a) Status Dashboard masih menyatakan angka lama sebagai status SEKARANG

`Obsidian/00_Index/Status Dashboard.md` — halaman pertama yang dibuka di vault —
masih menulis:

> \| 5 \| Evaluation \| 🟢 **Dataset QA_PIXEL (2026-10-31):** PSNR **60,05 dB** vs bicubic 58,21 …

Ini lebih berbahaya daripada dokumen arsip mana pun, karena dashboard dibaca lebih dulu.
Enam baris diperbaiki (data foundation, model, evaluation, GUI, paper, reproducibility)
dan satu catatan ditambahkan di atas tabel: angka berlaku sejak 2026-11-20, dataset EE,
exp_004.

#### (b) Bab II berdiri sendiri memuat 3 subbab yang BELUM ada di naskah final

Saat memeriksa `Laporan TA - Bab II Landasan Teori.md` sebelum melabelinya, ternyata
dokumen itu **tidak** memakai angka dataset lama — tetapi ia punya **10 subbab**
sementara Bab II di naskah final baru **7**:

| Subbab | Ada di draf | Ada di LENGKAP |
|---|:---:|:---:|
| 2.1–2.7 | ✅ | ✅ |
| **2.8 Penelitian Terkait di Indonesia** | ✅ | ❌ |
| **2.9 Posisi Penelitian: Celah dan Kebaruan** (+ **Tabel 2.1** perbandingan penelitian) | ✅ | ❌ |
| **2.10 Kerangka Pemikiran** | ✅ | ❌ |

Ini juga menjelaskan temuan **C9** pada audit awal ("tidak ada tabel perbandingan
penelitian"): tabel itu **sudah ada** di draf, hanya belum dipindahkan.

Draf diberi label **DRAF SUMBER** (bukan ARSIP, karena isinya masih berguna) dengan
catatan bahwa bila berbeda, versi LENGKAP yang berlaku. Ketiga subbab perlu dipindahkan
setelah disesuaikan — draf masih menyebut **Landsat 9** (3×) dan **QA_PIXEL** (4×).
**Belum dikerjakan**; menunggu keputusan penulis karena ini penulisan isi, bukan
pembersihan.

#### Verifikasi

Pemindaian ulang seluruh vault: dari 14 dokumen yang memuat angka dataset lama,
**9 berlabel ARSIP**, **5 memuatnya hanya sebagai konteks/arsip** (termasuk naskah EE
yang menyebut 29.956 sebagai pembanding), dan **1 adalah audit terkini** yang memang
mengutipnya sebagai temuan. Tidak ada dokumen tanpa penjelasan.

### Tahap 8 — CI, dan bug yang ditemukannya

`.github/workflows/ci.yml`: satu job di `ubuntu-latest`, Python 3.12, dipicu push ke
`main`, pull request, dan `workflow_dispatch`. `concurrency` membatalkan run lama pada
ref yang sama untuk menghemat menit CI (repo privat). Torch dipasang dari index CPU
karena runner tidak punya GPU.

Dua penjaga di dalamnya:

1. **Gagal bila tidak ada tes terkumpul.** Tanpa penjaga ini, `testpaths` yang salah
   membuat pytest keluar dengan kode 5 dan CI bisa tampak hijau tanpa menguji apa pun.
2. **Jumlah tes di README harus sama dengan koleksi sebenarnya.** README pernah
   menyebut 318 sementara kenyataannya 316.

Keduanya diuji lokal lebih dulu: lolos dengan angka benar, gagal dengan angka salah.

#### Bug portabilitas yang ditemukan CI pada run pertama

Run pertama: **1 failed, 288 passed, 27 skipped**.

```
tests/test_gui_upload_state.py::test_compute_cloud_qc_jalan_pada_berkas_kecil
  assert qc["qa_available"] is True   ->   assert False is True
```

Penyebabnya `find_qa_sidecar()` (`backend/src/data/preprocessing.py:254`): fungsi itu
menyusun kandidat berkas dengan ekstensi **`.tif` huruf kecil**, sedangkan unduhan
langsung dari USGS memakai **`.TIF` huruf besar**
(`LC09_..._ST_B10.TIF` + `LC09_..._QA_PIXEL.TIF`).

| | Windows | Linux |
|---|---|---|
| `Path.exists()` | tidak peka huruf → ketemu | **peka huruf → tidak ketemu** |
| Akibat | bug tersembunyi sejak awal | `qa_available=False`, masking QA_PIXEL tidak jalan padahal berkasnya ada |

Dampaknya nyata untuk rencana penelitian: **server kampus memakai Linux**. Data lokal
memakai `.tif` kecil karena pernah di-rename, sehingga bug ini tidak pernah terlihat
saat pengembangan di Windows.

Perbaikan: setelah mencoba nama persis, fungsi memindai isi folder dan mencocokkan nama
tanpa membedakan huruf besar/kecil.

`tests/test_qa_sidecar_portability.py` (baru, 5 tes) menguji sidecar `.tif` dan `.TIF`,
campuran kapitalisasi, tanpa sidecar, dan folder yang tidak ada. **Tes ini lulus di
Windows baik sebelum maupun sesudah perbaikan** — dibuktikan dengan menyimulasikan bug
lalu menjalankannya. Penjaganya memang CI Linux, dan itulah gunanya.

#### Hasil akhir

| | Tes terkumpul | Lulus | Skip |
|---|---:|---:|---:|
| Repo kerja (Windows, RTX 2060) | 321 | **321** | 0 |
| Salinan bersih (Windows) | 321 | 295 | 26 |
| CI (Linux, CPU) | 321 | 294 | 27 |

Selisih 1 tes antara Windows dan Linux terjelaskan: `test_residual_thermal_sr.py:168`
berjalan di mesin ber-CUDA dan skip di runner CPU. Seluruh 27 skip di CI sah — semuanya
butuh artefak di-`.gitignore` (dataset mentah, checkpoint, `demo_bundle/`, dataset terpak,
hasil uji berpasangan, vault).

### Tahap 7 — dependensi & konfigurasi tes

Empat cacat ditemukan, dua di antaranya berdampak langsung.

**a. `earthengine-api` tidak ada di `requirements.txt`** (KRITIS). Tiga skrip aktif
mengimpor `ee`: `export_java_gee.py`, `export_ee_v2.py`, `download_from_drive_ee.py`.
Mengikuti README (`pip install -r requirements.txt`) lalu menjalankan skrip GEE
berakhir `ImportError: No module named 'ee'`. Paketnya sudah ada di ketiga berkas
`*.lock.txt`, tetapi tidak di berkas yang dibaca pengguna.

**b. `psutil` tidak ada, dan ketiadaannya membuat pengaman RAM gagal terbuka**
(TINGGI). `frontend/app.py:995` memakai `psutil` untuk membaca RAM. Bila paket itu
tidak terpasang, `render_guard()` mengembalikan **`True`** dengan alasan "pemeriksaan
dilewati" — sehingga render mosaik yang butuh puncak ± 6,7 GB tetap dijalankan dan
berakhir OOM. Ini justru terjadi pada laptop sidang 8 GB yang seharusnya dilindungi
oleh pengaman tersebut. Karena itu `psutil` dideklarasikan sebagai dependensi wajib,
bukan opsional.

**c. `plotly` tidak terdaftar** meski `frontend/app.py` mengimpornya di tingkat modul
dan `tests/test_gui_smoke.py` merender berkas itu.

**d. `scikit-learn` terdaftar padahal tidak diimpor di mana pun** (hanya tersisa di
`legacy/test_smoke.py` yang kini diarsipkan).

**`pytest.ini`:** `testpaths = tests legacy` sementara `legacy/` ada di `.gitignore`.
Pada salinan bersih, pytest mengoleksi 307 tes, bukan angka yang dilaporkan — sehingga
"N passed" tidak dapat direproduksi. Diubah menjadi `testpaths = tests`; `legacy/`
(4 berkas, 9 tes) dipindah ke `G:/TA/_arsip_media/legacy_20261125/`. Tes legacy yang
masih relevan (`test_normalize_image`) ternyata sudah ada padanannya di
`tests/test_pipeline.py:13`, jadi tidak ada cakupan yang hilang.

**`setup.py`:** `python_requires=">=3.9"` tidak benar. Enam modul memakai sintaks union
PEP 604 (`X | None`) pada anotasi fungsi **tanpa** `from __future__ import annotations`,
sehingga anotasi dievaluasi saat impor dan Python 3.9 gagal dengan
`TypeError: unsupported operand type(s) for |`. Diubah menjadi `>=3.10`, dan prasyarat
Python dicantumkan di README.

**Tes penjaga baru:** `tests/test_requirements_parity.py` (7 tes) memastikan (i) setiap
import pihak ketiga punya entri requirements, (ii) tidak ada paket terdaftar yang tidak
dipakai, (iii) tiga paket kritis tidak hilang lagi, (iv) `python_requires >= 3.10`,
(v) `testpaths` tidak menunjuk folder yang di-`.gitignore`.

Uji negatif dilakukan: `earthengine-api` dihapus sementara dari `requirements.txt` →
tes **gagal** dengan pesan yang menunjuk berkas pemakainya, lalu dipulihkan.

Jumlah tes: **316** (309 + 7 penjaga baru). Pada salinan bersih: **290 passed,
26 skipped**.

### Tahap 6 — kelengkapan repo

Empat berkas yang sebelumnya tidak ada:

| Berkas | Isi | Catatan |
|---|---|---|
| `LICENSE` | MIT, **teks verbatim 21 baris** | tidak disisipi apa pun agar terdeteksi mesin |
| `NOTICE.md` | batas cakupan lisensi | memisahkan kode (MIT) dari naskah TA dan PDF pihak ketiga |
| `CONTRIBUTING.md` | panduan verifikasi + aturan kerja | ditulis untuk dua pembaca: pembimbing dan penulis |
| `CITATION.cff` | metadata sitasi CFF 1.2.0 | GitHub menampilkan tombol "Cite this repository" |
| `.env.example` | 10 variabel lingkungan yang benar-benar dipakai | menegaskan bahwa **tidak ada** API key yang dibutuhkan |

**Kesalahan yang saya buat lalu perbaiki sendiri:** versi pertama `LICENSE` saya
sisipi bagian "Cakupan lisensi" di bawah teks MIT. Akibatnya GitHub mendeteksi
lisensinya sebagai **`Other (NOASSERTION)`**, bukan MIT — teks MIT harus verbatim
agar dikenali pemindai. Perbaikannya: `LICENSE` dikembalikan ke teks kanonik, dan
catatan cakupan dipindah ke `NOTICE.md`. Setelah itu GitHub melaporkan
**`MIT License (MIT)`**, dan `community/profile` mendeteksi `CONTRIBUTING.md`.

Pelajaran yang berlaku umum: **jangan pernah menambahkan teks ke berkas lisensi
standar.** Letakkan pengecualian di `NOTICE`, bukan di `LICENSE`.

**Celah keamanan yang ditemukan:** `.gitignore` repo kerja **tidak memuat `.env`**.
Bila penulis membuat `.env` berisi `GEE_PROJECT` atau kredensial lain, berkas itu akan
ikut ter-commit. Ditambahkan `.env`, `.env.*`, dengan negasi `!.env.example`; diuji
dengan `git check-ignore` (`.env` → ter-ignore, `.env.example` → terlacak).

Sekaligus ditambahkan `paper/` (32 MB PDF pihak ketiga — risiko hak cipta bila repo
dibuka) dan media `TA_Meet/*.mp4|wav`.

**`CONTRIBUTING.md`** memuat tiga hal yang tidak ada di dokumen lain:

1. **Urutan baca 7 langkah** untuk pembimbing, dari tabel pemetaan sampai naskah.
2. **Definisi "verifikasi persamaan"** — mencocokkan *operator*, bukan kata; disertai
   tabel 8 persamaan dengan `path:baris` yang sudah diverifikasi satu per satu.
3. **Tiga jebakan arsitektur** yang paling mungkin ditanyakan penguji: `PixelShuffle`
   menghasilkan 64 kanal (bukan 1), adanya batas `α·tanh`, dan urutan `PixelShuffle`
   sebelum kepala residual — berbeda dari ESPCN asli.

### Tahap 5 — hasil pembersihan

Pemindaian awal audit (30 skrip mati) **terlalu longgar**: ia menghitung dokumen audit
sendiri sebagai "rujukan", dan tidak mendeteksi pemakaian bergaya `from inference import`.
Pemindaian ulang yang mengecualikan dokumen audit dan memeriksa pola import memberi
angka sebenarnya:

| Kategori | Jumlah | Tindakan |
|---|---:|---|
| Tidak dirujuk sama sekali | 28 | diarsipkan |
| Hanya dirujuk dokumen dataset lama | 8 | diarsipkan |
| **`inference.py`** | 1 | **dipertahankan** — dipakai `tests/test_inference.py` (15 tes) |
| Skrip tersisa | **45** | didokumentasikan di `backend/scripts/README.md` |

`backend/scripts/`: **81 → 45 skrip**. `configs/`: **19 → 7 aktif** + `_arsip/` berisi 12.

Config yang diarsipkan menyertakan resep yang **gagal** (`cmp_ee4_edsr.yaml`, divergen
pada PSNR 18,7 dB) — sengaja disimpan dengan README karena `cmp_ee4_edsr.yaml` dan
`cmp_ee4c_edsr.yaml` berbeda satu huruf tetapi hasilnya terpaut 35 dB.

Semua berkas **dipindah, bukan dihapus**: skrip ke
`G:/TA/_arsip_media/skrip_mati_20261125/` (dengan README alasan per berkas), config ke
`configs/_arsip/` (dengan README tabel). Hasil lama tetap dapat direproduksi.

**README repo kerja ditulis ulang.** Versi lamanya menyebut "Data: ERA5 + Landsat",
"235 test lulus", `debug_*.py` (sudah tidak ada), `app.py` sebagai GUI utama, dan
cloud masking QA_PIXEL sebagai protokol — semuanya bertentangan dengan keadaan
sekarang. Versi baru memuat angka resmi, protokol aktual, dan tautan ke dokumen kanonik.

### Temuan baru saat tahap 9b

Dua gambar Bab III yang tercetak di naskah ternyata **menggambarkan dataset lama**,
bukan dataset EE. Ini tidak terdeteksi pada audit awal karena pemeriksaan hanya
mencocokkan *keberadaan* berkas, bukan *isi* gambar.

| Gambar | Isi yang salah | Seharusnya |
|---|---|---|
| **3.1 Arsitektur** | "checkpoint terbaik (epoch 44)" (dari `checkpoints_qa`), "**loss komposit (MAE + MSE + gradien)**", input `24×24`, output `96×96` | epoch 19 (`exp_004`), **loss L1**, `64×64 → 256×256` |
| **3.2 Pipeline** | 15 tahap: "Cloud masking **QA_PIXEL**", `configs/exp_001.yaml`, `preprocess_java_patches.py`, `evaluate_final.py`, "Inferensi 20 scene", "**Mosaik + gap-fill**", "**Peta suhu Jawa**", patch `< 80 %` | 10 tahap sesuai §3.9: **tanpa QA_PIXEL**, `exp_004`, `preprocess_ee_patches.py`, `evaluate_ee_patches.py`, **tanpa mosaik**, patch `< 90 %` |

Akibatnya, naskah Bab III menyatakan "tanpa QA_PIXEL" dan "mosaik Jawa tidak
dihasilkan", sementara gambarnya justru menampilkan cloud masking QA_PIXEL dan peta
mosaik Jawa. Gambar dan teks saling bertentangan — dan gambarnya yang salah.

**Perbaikan:** kedua skrip gambar ditulis ulang agar seluruh angka/istilah dibaca dari
artefak (`configs/exp_004.yaml`, checkpoint `exp_004`, `ee_256_split.json`,
`analisis_bab4.json`), bukan ditulis manual. Skrip kini juga menyimpan **seluruh teks
yang digambar** ke sidecar JSON (`teks`), sehingga isi gambar dapat diperiksa tanpa
membuka PNG. Dua unit test baru (`tests/test_figure_text_parity.py`) menolak
munculnya istilah dataset lama pada gambar.

### Temuan tambahan saat verifikasi tahap 9b

**a. Repo publikasi gagal 7 tes pada salinan bersih.** Penyebabnya bukan kode, tetapi
tes yang bergantung pada artefak di-`.gitignore` tanpa penanda skip, ditambah satu tes
yang memaku path absolut mesin penulis:

| Tes | Masalah | Perbaikan |
|---|---|---|
| `test_demo_bundle` (2) | butuh `dataset/raw/…/ST_B10.tif` | `skipif` bila scene tidak ada |
| `test_gui_smoke` QC (2) | idem | `skipif` |
| `test_panel_qc_dua_varian` | idem | `skipif` |
| `test_figure_text_parity` arsitektur | butuh checkpoint `exp_004` | `skipif` |
| `test_penulis_vault_menunjuk_di_dalam_repo` | memaku `endswith("/TA/Anthel")` — mustahil lulus di checkout lain | diubah memeriksa **relasi** (vault di dalam root repo) |

Hasil: repo publikasi **283 passed, 26 skipped, 0 failed**; repo kerja **318 passed**
(kemudian menjadi 309 setelah `legacy` dikeluarkan dari `testpaths` — lihat tahap 7).

**b. Tes menulis catatan ke dalam repo.** `experiment_tracker` membuat
`Obsidian/08_Experiments/` setiap kali tes berjalan, sehingga salinan bersih langsung
kotor (`git status` → `?? Obsidian/`). Ditambahkan ke `.gitignore` repo publikasi.

**c. Satu tes sempat gagal intermiten** (`test_gui_mode_demo_tanpa_exception`, `OSError`)
pada satu dari empat kali eksekusi penuh, dan lulus pada eksekusi berikutnya. Belum
berhasil direproduksi; dicatat sebagai **flake** yang perlu diawasi, bukan sebagai
kegagalan tetap.

### Temuan tambahan yang belum dikerjakan

**Gambar 4.4 (antarmuka purwarupa) masih tangkapan layar GUI lama.** Berkas
`gambar_4_4_gui.png` bertanggal 5 Nov, diambil dari `localhost:8501` — yaitu
`frontend/app.py` (dataset Landsat 9, menampilkan "win-rate 99,96 % · 24.593 patch").
Perlu tangkapan layar baru dari `app_hasil_ee.py` (port 8502).

---

## Ringkasan

| Kategori | Temuan | Kritis | Tinggi | Sedang | Rendah |
|---|---:|---:|---:|---:|---:|
| A. Seharusnya tidak ada (sampah, duplikat, mati) | 21 | 2 | 4 | 8 | 7 |
| B. Seharusnya ada tetapi tidak ada | 14 | 3 | 4 | 5 | 2 |
| C. Kurang / lemah (mutu) | 11 | 1 | 3 | 5 | 2 |
| **Total** | **46** | **6** | **11** | **18** | **11** |

Ukuran proyek: **23.412 baris** kode `backend/` (16.003 di antaranya skrip), **81 skrip** di `backend/scripts/`, **19 config**, **316 tes** (307 pada salinan bersih), **46 dokumen** `docs/` + `Obsidian/`.

---

## A. Yang seharusnya TIDAK ada di proyek

### A1. KRITIS — `docs/ANGKA_RESMI.md` memuat angka dataset LAMA

Berkas yang oleh naskah disebut "sumber tunggal angka" di dalam repo ternyata masih versi
**2026-10-31**, dataset `patches_qa` (Landsat 9), patch 96, PSNR **60,046 dB**.

```
docs/ANGKA_RESMI.md   → 60,046 · 58,214 · 57,040  (dataset lama, protokol QA_PIXEL)
Naskah Bab IV         → 55,579 · 54,067 · 54,285  (dataset EE, exp_004)
```

Ini justru berkas pertama yang akan dibuka mas Ahmad untuk mencocokkan angka. Sekarang
isinya bertentangan dengan naskah. Versi yang benar ada di
`Obsidian/09_Results/ANGKA RESMI.md`.

**Tindakan:** ganti isi `docs/ANGKA_RESMI.md` dengan versi EE, atau hapus berkasnya dan
arahkan seluruh rujukan ke satu lokasi.

### A2. KRITIS — dua berkas `ANGKA RESMI` dengan isi berbeda

| Berkas | Tanggal | Angka | Status |
|---|---|---|---|
| `docs/ANGKA_RESMI.md` | 2026-10-31 | 60,046 dB | **basi** |
| `docs/_ANGKA_RESMI_20261029.md` | 2026-10-29 | (versi lebih lama lagi) | **basi** |
| `Obsidian/09_Results/ANGKA RESMI.md` | 2026-11-20 | 55,579 dB | benar |

Tiga berkas bernama hampir sama dengan dua isi berbeda = jaminan tertukar.

**Tindakan:** sisakan satu. Arsipkan dua lainnya dengan nama yang jelas menyatakan
"ARSIP — JANGAN DIPAKAI".

### A3. TINGGI — sampah editor di root

```
'                              ← berkas bernama satu tanda kutip
Untitled.canvas
Untitled 1.canvas
Untitled.base
Welcome to Engram.md
2026-10-07.md
```

Semuanya artefak Obsidian/editor, bukan bagian penelitian.

### A4. TINGGI — log graphify di root

```
graphify-build.log   1,2 KB
graphify-semantic.log   2,0 KB
graphify-semantic2.log  15,4 KB
```

Keluaran alat, seharusnya masuk `.gitignore`.

### A5. TINGGI — berkas data raksasa di dalam folder repo

| Berkas/folder | Ukuran | Masalah |
|---|---:|---|
| `TA_Meet/` | **8,4 GB** | rekaman video/audio bimbingan, tidak ada hubungannya dengan kode |
| `dataset_backup_20261117.tar` | **7,6 GB** | cadangan dataset, sudah ada di `dataset/` |
| `paper/` | 32 MB | PDF paper orang lain — **risiko hak cipta** bila repo dibuka |

Total **16 GB** materi yang tidak perlu ada di folder kerja. `TA_Meet/` berisi
`meet_TA_01.mp4` dan `.wav` — kalau laptop di-`git status` atau di-zip, ini yang bikin
lambat.

### A6. TINGGI — dokumen internal agen

```
HERMES_PROMPT_Prototype_v0.1_Thermal_Super_Resolution.md   14,2 KB
PANDUAN UTAMA PENGEMBANGAN TA.md                          37,5 KB
AGENTS.md                                                  3,3 KB
```

Ketiganya instruksi untuk asisten AI, bukan bagian TA. Tidak masalah disimpan lokal,
tetapi tidak boleh ikut ke repo yang diperiksa pembimbing.

### A7. SEDANG — skrip probe/debug (7 berkas)

```
backend/scripts/_cek_metrik_gui.py
backend/scripts/_dump_gui.py
backend/scripts/_vdsr_recipe_test.py
backend/scripts/_vdsr_recipe_test2.py
backend/scripts/_vdsr_recipe_test3.py
backend/scripts/_vdsr_recipe_test4.py
backend/scripts/_vdsr_recipe_test4.py
```

Nama berawalan `_` menandakan sekali pakai. Empat varian `_vdsr_recipe_test` adalah sisa
pencarian resep VDSR yang akhirnya tidak dipakai.

### A8. SEDANG — skrip audit opini (3 berkas)

```
backend/scripts/audit_opini_kedua.py
backend/scripts/audit_opinion2.py
backend/scripts/audit_tiga_lapis.py
```

Alat untuk meminta opini model lain. **0 rujukan** di seluruh repo. Bukan bagian
penelitian, dan `audit_opini_kedua.py` + `audit_opinion2.py` tampak duplikat.

### A9. SEDANG — 9 varian skrip render peta, hanya 1 dipakai

| Skrip | Dirujuk | Keterangan |
|---|---:|---|
| `render_java_v5.py` | 16 | **dipakai** |
| `render_java_v3.py` | 1 | rujukan sisa |
| `render_java_panels.py` | 1 | rujukan sisa |
| `render_java_v2.py` | 0 | mati |
| `render_java_v4.py` | 0 | mati |
| `render_java_clean.py` | 0 | mati |
| `render_mosaic_final.py` | 0 | mati |
| `render_mosaic_hr.py` | 0 | mati |

Delapan berkas yang tidak lagi dipakai, semuanya hasil iterasi yang sudah digantikan v5.
Menyesatkan pembaca yang mencoba mencari "skrip resmi pembuat peta".

### A10. SEDANG — 2 skrip tangkapan layar CDP

```
backend/scripts/capture_gui_cdp.py
backend/scripts/capture_gui_cdp2.py
```

Alat bantu pengambilan tangkapan layar GUI. Sudah tidak dipakai (0 rujukan).

### A11. SEDANG — skrip unduh/ekspor yang tertinggal

```
backend/scripts/download_from_drive.py        0 rujukan
backend/scripts/generate_prototype_data.py    0 rujukan
backend/scripts/inference_full_java.py        0 rujukan
backend/scripts/inspect_datasets.py           0 rujukan
```

`download_from_drive.py` dan `download_from_drive_ee.py` juga hampir duplikat.

### A12. SEDANG — 10 config duplikat dari iterasi resep

Dari 19 config, yang benar-benar dipakai naskah hanya **5**:

```
exp_004.yaml              (utama)
cmp_ee4c_edsr.yaml        (pembanding final)
cmp_ee4c_espcn.yaml
cmp_ee4c_vdsr.yaml
exp_002.yaml / exp_003.yaml (eksperimen patch size, untuk pembahasan)
```

Sisanya sisa percobaan dan harus dibuang atau dipindah ke `configs/_arsip/`:

```
cmp_ee_*.yaml (3)   cmp_ee4_*.yaml (2)   cmp_ee4b_*.yaml (2)
cmp_ee50_*.yaml (2) cmp_edsr/espcn/vdsr.yaml (3)   exp_001.yaml
```

Bahaya nyata: `cmp_ee4_edsr.yaml` (divergen, PSNR 18,7 dB) dan `cmp_ee4c_edsr.yaml`
(berhasil, 54,285 dB) berbeda **satu huruf** di nama, dengan hasil sangat berbeda.

### A13. SEDANG — dokumen kerja internal (9 berkas di `docs/`)

```
docs/incident_unknown_edits_20261028.md
docs/server_handoff.md
docs/server_handoff_linux.md
docs/hemat_daya_training.md
docs/demo_sidang_laptop_8gb.md
docs/gee_iam_fix.md
docs/research_readiness_report.md
docs/prompt_tampilan_gui.md
docs/CODEX/ , docs/gui_antislop/
```

Semuanya catatan operasional, bukan bagian metodologi. `incident_unknown_edits` bahkan
merekam insiden berkas berubah tanpa diketahui — tidak layak masuk repo yang diperiksa.

### A14. RENDAH — `legacy/` dan `.qodo/`

`legacy/` berisi `app_legacy_backup.py`, `gui_menu_legacy_backup.py`,
`test_pipeline_legacy_backup.py`, `test_smoke.py`. Sudah di-`.gitignore`, tetapi masih
ada di disk dan **masih dikoleksi pytest** (lihat B6).

`.qodo/` folder kosong sisa plugin.

### A15. RENDAH — `notebooks/` tidak terpakai

```
notebooks/TA_Final_Thermal_SR.ipynb
notebooks/thesis_presentation.ipynb
notebooks/create_notebook.py
```

Tidak dirujuk naskah, tidak dipakai di alur reproduksi. Naskah merujuk skrip, bukan
notebook. Bila tetap disimpan, perlu dinyatakan statusnya.

### A16. RENDAH — `.gitattributes` hanya 1 baris

```
graphify-out/graph.json merge=graphify
```

Tidak ada normalisasi akhir baris, tidak ada penanda biner untuk `.npz`/`.png`/`.pth`.
Akibatnya setiap `git add` di Windows memunculkan puluhan peringatan CRLF (terbukti saat
menyiapkan repo publikasi).

### A17. RENDAH — 30 dari 81 skrip tidak dirujuk di mana pun

Daftar lengkap ada di Lampiran 1. Ini 37% dari `backend/scripts/` yang tidak bisa
dijelaskan asalnya oleh pembaca baru.

### A18. RENDAH — `outputs/checkpoints/` berisi 28 direktori, banyak sisa percobaan

```
_archive/  _damaged_smoke_run_20261018/  _exp002_smoke/
cmp_espcn_partial_epoch7/  cmp_espcn_partial_failed_run/  cmp_espcn_partial_slowrun/
cmp_vdsr_partial_failed_run/  cmp_vdsr_plateau_no_gradclip/
cmp_ee_*  cmp_ee4_*  cmp_ee4b_*  cmp_ee50_*   (sisa resep yang gagal)
```

Tidak masuk git (`outputs/` di-ignore), tetapi membingungkan saat mencari bobot resmi.
Yang resmi hanya: `exp_004/`, `cmp_ee4c_edsr/`, `cmp_ee4c_espcn/`, `cmp_ee4c_vdsr/`.

### A19. RENDAH — dua skrip alat Obsidian di `scripts/`

```
scripts/graphify_tidy_view.py
scripts/obsidian_graph_tidy.py
```

Alat pengelola vault, bukan bagian pipeline penelitian.

### A20. RENDAH — `start_hasil.bat` hanya memeriksa checkpoint exp_002

Skrip memblokir jalan bila `outputs/checkpoints/exp_002/best_model.pth` tidak ada,
padahal angka resmi berasal dari **exp_004**. Pengguna yang menghapus exp_002 akan
mendapat pesan "jalankan training dulu" padahal model resminya ada.

### A21. RENDAH — `docs/supervisor_brief_qa_reexport.md` menyebut re-export yang DITUNDA

Dokumen permohonan ekspor ulang masih ada, sementara keputusan terakhir adalah menunda
dan fokus ke naskah. Perlu diberi label status agar tidak dibaca sebagai permintaan aktif.

---

## B. Yang seharusnya ADA tetapi TIDAK ada

### B1. KRITIS — `frontend/app.py` masih memakai checkpoint dataset LAMA

Ini temuan paling berdampak untuk sidang. `start.bat` → `frontend/gui_menu.py` →
`frontend/app.py`, dan berkas itu memilih checkpoint dari:

```python
frontend/app.py:76-78
os.path.join(_PROJECT_ROOT, "outputs", "checkpoints_qa"),
os.path.join(_PROJECT_ROOT, "outputs", "checkpoints_bicubic"),
os.path.join(_PROJECT_ROOT, "outputs", "checkpoints"),      ← jatuh ke sini
```

Isi `outputs/checkpoints/best_model.pth` yang termuat:

```
epoch      = 38
exp_id     = exp_001          (bukan exp_004)
patch_size = 96 / 24          (bukan 256 / 64)
temp_max   = 100.0            (bukan 90.0)
loss       = mse + adam       (bukan L1 + AdamW)
```

Artinya **demo resmi yang dibuka lewat `start.bat` menjalankan model yang tidak
dilaporkan di naskah**, dengan normalisasi berbeda (`temp_max` 100 vs 90). Model yang
benar ada di `outputs/checkpoints/exp_004/best_model.pth` tetapi tidak pernah dipilih
oleh GUI.

Sementara GUI yang benar (`frontend/app_hasil_ee.py`) hanya bisa dibuka lewat
`start_hasil.bat`, dan naskah Bab IV §4.8 menyebut "purwarupa GUI" tanpa membedakan
keduanya.

**Tindakan:** jadikan `exp_004` pilihan pertama di `_dir_ckpt_resmi()`, dan satukan
kedua GUI atau nyatakan mana yang resmi.

### B2. KRITIS — tidak ada `LICENSE`

Repo tanpa lisensi secara hukum berarti "semua hak dilindungi" — pembimbing secara
teknis tidak punya izin menyalin kode untuk diperiksa. Untuk repo privat dampaknya kecil,
tetapi ini kelengkapan standar yang akan ditanyakan.

### B3. KRITIS — tidak ada `.env.example`

Kode memerlukan kredensial Earth Engine (`earthengine authenticate`) dan Google Drive,
tetapi tidak ada berkas contoh variabel lingkungan. Pembaca tidak tahu apa yang harus
diisi.

### B4. TINGGI — tidak ada CI (`.github/workflows/`)

316 unit test ada, tetapi tidak pernah dijalankan otomatis. Untuk verifikasi pembimbing,
satu workflow yang menjalankan `pytest` pada setiap push akan menjadi bukti bahwa kode
tidak rusak — jauh lebih kuat daripada klaim "sudah saya tes".

### B5. TINGGI — tidak ada `CITATION.cff`

Naskah akan disitasi. Berkas sitasi standar belum ada, sehingga tidak ada cara formal
mengutip repo ini.

### B6. TINGGI — `pytest.ini` merujuk folder yang tidak ada di repo

```ini
testpaths = tests legacy
```

`legacy/` ada di `.gitignore`. Pada salinan bersih, `pytest` mengoleksi **307 tes**,
bukan 316 — selisih 9 tes berasal dari `legacy/test_smoke.py`. Pembimbing yang menjalankan
`pytest` akan mendapat angka berbeda dari yang dilaporkan.

**Tindakan:** hapus `legacy` dari `testpaths`, atau pindahkan tes yang masih relevan ke
`tests/`.

### B7. TINGGI — `requirements.txt` tidak memuat `earthengine-api`

Enam skrip mengimpor `ee`:

```
backend/scripts/download_java_gee.py
backend/scripts/export_java_gee.py
backend/scripts/download_from_drive_ee.py
backend/scripts/download_from_drive.py
backend/scripts/capture_gui_cdp.py
backend/scripts/capture_gui_cdp2.py
```

`earthengine-api==1.7.46` ada di `requirements.lock.txt`, `requirements-cpu.txt`, dan
`requirements-linux.txt`, tetapi **tidak** di `requirements.txt`. Mengikuti README
(`pip install -r requirements.txt`) lalu menjalankan skrip GEE akan gagal `ImportError`.

### B8. SEDANG — `CONTRIBUTING.md` / panduan review untuk pembimbing

Tidak ada berkas yang memberi tahu mas Ahmad: berkas mana yang harus dibaca lebih dulu,
apa yang dimaksud "verifikasi persamaan", dan bagaimana memberi komentar. README sudah
memuat §4 pemetaan, tetapi tidak ada instruksi review.

### B9. SEDANG — tidak ada skrip reproduksi sekali jalan

Perintah reproduksi tersebar di README §5 (5 blok perintah) dan `docs/`. Tidak ada
`make reproduce` atau `scripts/reproduce.sh` yang menjalankan seluruh rantai dari patch
sampai angka. Pembimbing harus menyalin perintah satu per satu.

### B10. SEDANG — `Daftar Tabel` kehilangan Tabel 3.5

Naskah punya **12 tabel berlabel** tetapi Daftar Tabel hanya memuat **11**. Yang hilang:

> Tabel 3.5 — Metrik dan maknanya

### B11. SEDANG — penomoran berkas Gambar 4.4 tidak sesuai

Daftar Gambar menyebut **Gambar 4.4 Antarmuka purwarupa**, dan di badan naskah labelnya
benar (`**Gambar 4.4**`), tetapi berkasnya bernama **`gambar_4_5_gui.png`**. Tidak ada
Gambar 4.5 di naskah. Berkas gambar seharusnya dinamai sesuai nomor yang dipakai.

### B12. SEDANG — naskah Bab V versi berdiri sendiri masih memakai angka lama

`Obsidian/10_Paper/Laporan TA - Bab V Kesimpulan.md` mengandung **5 kemunculan** angka
dataset lama (60,05 / 58,21 / 24.593). Begitu pula:

| Berkas | Kemunculan angka lama |
|---|---:|
| `Laporan TA - Bab I-V.md` | 29 |
| `Laporan TA - Bab IV Hasil dan Pembahasan.md` | 17 |
| `Laporan TA - Bab I Pendahuluan.md` | 7 |
| `Laporan Program - Arsitektur & Pipeline.md` | 7 |
| `Laporan TA - Bab V Kesimpulan.md` | 5 |
| `Laporan TA - Bab III Metodologi.md` | 2 |

Dokumen final `Laporan TA - LENGKAP (Dataset EE).md` sudah bersih (0 kemunculan), tetapi
berkas-berkas terpisah ini masih ada dan bisa dibuka tanpa sengaja.

### B13. RENDAH — tidak ada `CHANGELOG.md`

Tiga hari kerja intensif menghasilkan 4 commit; riwayat perubahan angka (60,05 → 55,58)
tidak tercatat dalam bentuk changelog.

### B14. RENDAH — tidak ada README di `backend/scripts/`

81 skrip tanpa satu halaman indeks. Tidak ada cara bagi pembaca baru untuk tahu bahwa
`preprocess_ee_patches.py` → `train_exp_001.py` → `evaluate_ee_patches.py` →
`analisis_ee_bab4.py` adalah urutan yang benar.

---

## C. Kurang / lemah (mutu)

### C1. KRITIS — dua GUI, dan yang resmi bukan yang di-`start.bat`

Sudah diuraikan di B1. Ditambah: `frontend/app.py` berukuran **69,5 KB** (1.500+ baris)
sementara `app_hasil_ee.py` hanya 13,7 KB. Yang besar memuat fitur lama (unggah berkas,
ERA5, peta Jawa penuh) yang tidak relevan dengan dataset EE dan berisiko menampilkan
angka yang tidak ada di naskah.

### C2. TINGGI — tidak ada peta skrip → eksperimen

`backend/scripts/` memuat 81 berkas, 30 di antaranya tanpa rujukan. Tidak ada satu
dokumen pun yang memetakan "skrip mana menghasilkan angka di Tabel 4.2".

### C3. TINGGI — angka resmi tidak ter-versi di repo kerja

`results/` ada di `.gitignore`, sehingga `results/exp_004/analisis_bab4.json` — sumber
semua angka Bab IV — **tidak masuk riwayat git** repo kerja. Pada repo publikasi berkas
ini dipaksa masuk (9 berkas), tetapi repo kerja tetap tidak punya jejak perubahannya.
Bila JSON ini berubah, tidak ada cara mengetahui kapan dan mengapa.

### C4. TINGGI — satu seed

Seluruh angka dari seed 42. Naskah sudah menyatakan ini sebagai keterbatasan (§4.9.5
butir 6, §5.2 butir 5), tetapi belum ada rencana eksekusi. Pengulangan 3 seed pada model
utama saja berbiaya ±24 menit dan akan menutup satu pertanyaan penguji.

### C5. SEDANG — `docs/decision_log.md` 26 keputusan tanpa indeks

DEC-001…DEC-026 tumbuh menjadi dokumen panjang tanpa daftar isi. Pembimbing yang ingin
tahu "kenapa patch 256" harus mencari manual. Perlu tabel indeks di kepala dokumen.

### C6. SEDANG — tidak ada tabel hasil per tanggal dalam bentuk mesin-terbaca

Naskah Tabel 4.5 (PSNR per tanggal) berasal dari `analisis_bab4.json`, tetapi tidak ada
ekspor CSV. Pembimbing yang ingin memeriksa ulang harus membaca JSON bertingkat.

### C7. SEDANG — klaim "316 tes" tidak dapat direproduksi

Lihat B6. Angka yang dilaporkan (316) berbeda dengan yang didapat pada salinan bersih
(307). Perlu diselaraskan atau disebut sebagai "307 tes unit + 9 tes legacy".

### C8. SEDANG — `Daftar Isi` naskah hanya satu paragraf

```markdown
Bagian Awal (a–j) · BAB I ... · BAB V ... · Daftar Pustaka · Lampiran
```

Belum berupa daftar isi bertingkat dengan nomor halaman seperti yang diharapkan pada
laporan TA. Sama untuk Daftar Tabel/Gambar: kolom "Halaman" masih berisi `…`.

### C9. SEDANG — tidak ada bab "Tinjauan Pustaka" terpisah

Naskah menempatkan seluruh landasan teori di Bab II dan studi terdahulu di §1.1(c).
Banyak pedoman TA meminta Bab II berisi "Tinjauan Pustaka" dengan tabel perbandingan
penelitian terdahulu. Naskah sudah punya tabel gap (§1.1d) tetapi tidak punya tabel
perbandingan penelitian (penulis, tahun, metode, data, hasil, keterbatasan).

### C10. RENDAH — abstrak belum ada versi angka signifikansi

Abstrak menyebut r_rb = 1,000 tetapi tidak menyebut nilai p. Wajar untuk abstrak, tetapi
konsisten dengan Bab IV yang menyebut p = 1,5×10⁻¹⁴⁹.

### C11. RENDAH — `README.md` repo kerja (7,1 KB) tidak sinkron dengan repo publikasi

README repo kerja masih menyebut "Data: ERA5 + Landsat Thermal Images" dan struktur
folder lama. README repo publikasi sudah benar (dataset EE). Dua README berbeda untuk
proyek yang sama.

---

## Lampiran 1 — 30 skrip tanpa rujukan

```
_cek_metrik_gui.py          _dump_gui.py
_vdsr_recipe_test.py        _vdsr_recipe_test2.py
_vdsr_recipe_test3.py       _vdsr_recipe_test4.py
aggregate_rebuild_summary.py    analisis_tekstur.py
assemble_laporan.py         audit_opini_kedua.py
audit_opinion2.py           audit_tiga_lapis.py
build_notebook.py           build_program_bundle.py
capture_gui_cdp.py          capture_gui_cdp2.py
download_java_gee.py        evaluate_baseline.py
evaluate_exp_001.py         evaluate_model.py
gambar_bab4_ee.py           generate_prototype_data.py
generate_synthetic_data.py  inference_full_java.py
inspect_datasets.py         kurva_latih.py
make_baseline_figure.py     make_comparison_scene.py
make_report_graphs.py       make_sample_figure.py
```

Catatan: `gambar_bab4_ee.py`, `analisis_ee_bab4.py`, dan `make_arch_figure.py`
menghasilkan gambar/angka yang **dipakai** naskah, tetapi tidak dirujuk oleh skrip atau
dokumen lain — hanya oleh README repo publikasi. Ini perlu dibedakan dari yang benar-benar
mati saat pembersihan.

---

## Lampiran 2 — Urutan pembersihan yang disarankan

| Tahap | Isi | Risiko | Waktu |
|---|---|---|---|
| 1 | Ganti `docs/ANGKA_RESMI.md` dengan versi EE; beri label ARSIP pada 2 versi lama | nol | 5 menit |
| 2 | Pindahkan `TA_Meet/` (8,4 GB) dan `dataset_backup_20261117.tar` (7,6 GB) ke luar folder repo | nol | 10 menit |
| 3 | Hapus sampah root (`'`, `Untitled*`, `Welcome to Engram.md`, `2026-10-07.md`, `graphify-*.log`) | nol | 2 menit |
| 4 | Perbaiki `frontend/app.py` agar memilih `exp_004` lebih dulu | **sedang** — perlu uji GUI | 30 menit |
| 5 | Hapus 30 skrip mati + 10 config duplikat (pindah ke `_arsip/`) | rendah | 20 menit |
| 6 | Tambah `LICENSE`, `.env.example`, `CITATION.cff`, `CONTRIBUTING.md` | nol | 20 menit |
| 7 | Perbaiki `requirements.txt` (+`earthengine-api`), `pytest.ini` (hapus `legacy`) | rendah | 5 menit |
| 8 | Tambah `.github/workflows/ci.yml` (pytest) | rendah | 15 menit |
| 9 | Lengkapi Daftar Tabel (Tabel 3.5), ganti nama `gambar_4_5_gui.png` → `gambar_4_4_gui.png` | nol | 5 menit |
| 10 | Beri label ARSIP pada 9 dokumen bernaskah lama yang masih memuat angka 60,05 | nol | 10 menit |
| 11 | Tambah `backend/scripts/README.md` (peta 81 skrip → peran) | nol | 30 menit |
| 12 | Jalankan 3 seed untuk model utama | **selesai** | 12 menit mesin (342 + 335 s) |

---

## Kaitan

- Angka resmi: `Obsidian/09_Results/ANGKA RESMI.md`
- Naskah final: `Obsidian/10_Paper/Laporan TA - LENGKAP (Dataset EE).md`
- Repo: https://github.com/Bilgnc/TA-ThermalSR (private)
- Audit sebelumnya: `Obsidian/10_Paper/Audit Eksternal fable5 - 2026-11-05.md`
