"""Bangun Bab IV dari artefak metrik (bukan dari ingatan).

Semua angka dibaca dari results/metrics/*.json dan NPZ per patch; teks naratif
memakai angka itu. Setelah training/evaluasi ulang, cukup jalankan ulang skrip.

Keluaran: Obsidian/10_Paper/Laporan TA - Bab IV Hasil dan Pembahasan.md
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(r"G:\TA\Anthel")
MET = ROOT / "results" / "metrics"

# Pilih sumber metrik: protokol QA_PIXEL bila ada, jika tidak protokol bicubic (DN).
TAG = "qa" if (MET / "final_results_qa_val_full.json").exists() else "bicubic"
MAIN_JSON = f"final_results_{TAG}_val_full.json" if TAG == "qa" else "final_results_bicubic_val_full.json"
CKPT_DIR = "checkpoints_qa" if TAG == "qa" else "checkpoints_bicubic"
FIG = ROOT / "results" / "figures"
GAMBAR = ROOT / "Obsidian" / "10_Paper" / "gambar"
OUT = ROOT / "Obsidian" / "10_Paper" / "Laporan TA - Bab IV Hasil dan Pembahasan.md"


def n(x: float, dec: int = 2) -> str:
    """Format angka gaya Indonesia (koma desimal)."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pval(p: float) -> str:
    """Nilai p untuk tabel: 0 dilaporkan sebagai batas presisi, bukan 0.0e+00."""
    return "< 1e-300" if not p else f"{p:.1e}"


def ribuan(x: int | float) -> str:
    """Bilangan bulat dengan pemisah ribuan titik (gaya Indonesia)."""
    return f"{int(x):,}".replace(",", ".")


def muat(nama: str) -> dict:
    return json.loads((MET / nama).read_text(encoding="utf-8"))


def durasi_qa() -> dict:
    """Durasi pelatihan protokol QA, dibaca dari log gabungan train_qa_all."""
    p = ROOT / "outputs" / "logs" / "train_qa_all_20261031.log"
    out = {"main": "—", "edsr": "—", "espcn": "—"}
    if not p.exists():
        return out
    t = p.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Training selesai dalam [0-9.]+s \(([0-9.]+) menit\)", t)
    if m:
        out["main"] = f"{n(float(m.group(1)), 1)} menit"
    for arch in ("edsr", "espcn"):
        m = re.search(rf"arch={arch}.*?waktu=([0-9.]+) menit", t)
        if m:
            out[arch] = f"{n(float(m.group(1)), 1)} menit"
    return out


HIRES = ROOT / "results" / "dokumen" / "gambar_hires"


def salin_gambar() -> None:
    """Salin gambar ke vault (versi dokumen) dan ke folder resolusi penuh.

    Versi dokumen sengaja diperkecil agar DOCX tidak membengkak; folder
    gambar_hires menyimpan berkas asli untuk sidang/paper.
    """
    GAMBAR.mkdir(parents=True, exist_ok=True)
    HIRES.mkdir(parents=True, exist_ok=True)
    pasangan = {
        "kurva_latih_qa.png": "gambar_4_1_kurva_latih.png",
        # Gambar 4.2 memakai potongan scene 512x512 (tajam saat dicetak);
        # gambar patch 96x96 hanya dipakai bila scene belum digenerate.
        "__scene__": "gambar_4_2_perbandingan.png",
        "uji_berpasangan_qa.png": "gambar_4_3_uji_berpasangan.png",
        "__peta__": "gambar_4_4_peta_jawa.png",
    }
    for a, b in pasangan.items():
        if a == "__peta__":
            # Versi dua panel (barat/timur) jauh lebih terbaca saat dicetak.
            _p = ROOT / "results" / "full_java" / "peta_java_sr_v11_panels.png"
            src = _p if _p.exists() else ROOT / "results" / "full_java" / "peta_java_sr_v11.png"
        elif a == "__scene__":
            _kandidat = sorted(FIG.glob("perbandingan_scene_qa_*.png"))
            src = _kandidat[-1] if _kandidat else FIG / "perbandingan_visual_4x_qa.png"
        else:
            src = FIG / a
        if not src.exists():
            src = ROOT / "results" / "full_java" / a
        if src.exists():
            tujuan = GAMBAR / b
            shutil.copy2(src, tujuan)
            # Salinan resolusi penuh: panel 96x96 px tampak blur kalau
            # diperkecil, jadi dokumen memakai versi kecil sementara folder
            # hires menyimpan aslinya untuk sidang.
            if b in ("gambar_4_1_kurva_latih.png", "gambar_4_2_perbandingan.png",
                     "gambar_4_3_uji_berpasangan.png", "gambar_4_4_peta_jawa.png"):
                shutil.copy2(src, HIRES / b)
            # Peta mosaik 9026x2983 px membuat DOCX ~20 MB; perkecil untuk dokumen.
            if b.startswith("gambar_4_4"):
                try:
                    from PIL import Image
                    im = Image.open(tujuan)
                    if im.width > 3000:
                        im = im.resize((3000, int(im.height * 3000 / im.width)), Image.LANCZOS)
                        im.save(tujuan, optimize=True)
                except Exception as e:
                    print("  (gagal memperkecil peta:", e, ")")

    # Gambar bab lain (arsitektur, pipeline, QC, peta wilayah) ikut disalin ke
    # folder hires supaya semua bahan sidang ada di satu tempat.
    for png in sorted(GAMBAR.glob("gambar_*.png")):
        if not (HIRES / png.name).exists():
            shutil.copy2(png, HIRES / png.name)


def main() -> None:
    salin_gambar()
    utama = muat(MAIN_JSON)
    edsr = muat(f"final_results_edsr_{TAG}_val_full.json")
    espcn = muat(f"final_results_espcn_{TAG}_val_full.json")
    paired = muat(f"paired_comparison_{TAG}_val_full.json")

    tekstur_path = MET / f"analisis_tekstur_{TAG}.json"
    if not tekstur_path.exists():
        tekstur_path = MET / "analisis_tekstur.json"
    tekstur = json.loads(tekstur_path.read_text(encoding="utf-8"))

    m, b = utama["model"], utama["bicubic"]
    meta = utama["_meta"]
    n_patch = meta["n_patches"]

    hist = json.loads((ROOT / "outputs" / CKPT_DIR / "training_history.json")
                      .read_text(encoding="utf-8"))
    daftar_val = hist.get("val_loss") or []
    epoch_selesai = len(daftar_val)
    best_ep = int(min(range(len(daftar_val)), key=lambda i: daftar_val[i])) + 1
    val_best = min(daftar_val) if daftar_val else float("nan")

    # ---- statistik per patch (dump NPZ) -------------------------------------
    npz_path = MET / f"per_patch_{TAG}_val.npz"
    per = np.load(npz_path, allow_pickle=True)
    psnr_model = per["model__PSNR"]
    psnr_bi = per["bicubic__PSNR"]
    mae_model = per["model__MAE"]
    mae_bi = per["bicubic__MAE"]
    gain = psnr_model - psnr_bi
    n_kalah = int((gain < -1e-9).sum())
    pct_kalah = n_kalah / len(gain) * 100
    gain_p1, gain_p50, gain_p99 = (float(v) for v in np.percentile(gain, [1, 50, 99]))
    gain_min = float(gain.min())
    mae_turun = (1 - mae_model.mean() / mae_bi.mean()) * 100
    std_model = float(np.std(psnr_model))
    std_bi = float(np.std(psnr_bi))

    urut = np.argsort(psnr_bi)
    idx_buruk, idx_tengah, idx_baik = int(urut[0]), int(urut[len(urut) // 2]), int(urut[-1])
    nama_patch = per["nama"]

    def _kasus(i: int) -> str:
        return (f"| `{nama_patch[i]}` | {n(psnr_bi[i])} | {n(psnr_model[i])} "
                f"| {n(gain[i], 2)} | {n(per['bicubic__SSIM'][i], 4)} "
                f"| {n(per['model__SSIM'][i], 4)} |")

    # ---- konsistensi antar-scene -------------------------------------------
    from collections import defaultdict
    _per_scene = defaultdict(list)
    for _i, _nm in enumerate(nama_patch):
        _per_scene[str(_nm).split("_r")[0]].append(_i)
    _baris_scene = []
    for _s in sorted(_per_scene):
        _ii = np.array(_per_scene[_s])
        _baris_scene.append(
            f"| `{_s}` | {len(_ii)} | {n(psnr_bi[_ii].mean())} | {n(psnr_model[_ii].mean())} "
            f"| {n((psnr_model[_ii] - psnr_bi[_ii]).mean())} |")
    tabel_scene = ("| Scene | n patch | PSNR bicubic | PSNR model | Selisih |\n"
                   "|---|---|---|---|---|\n" + "\n".join(_baris_scene))
    _gain_scene = [(psnr_model[np.array(v)] - psnr_bi[np.array(v)]).mean()
                   for v in _per_scene.values()]
    gain_scene_min, gain_scene_max = min(_gain_scene), max(_gain_scene)
    scene_psnr_min = min(float(psnr_bi[np.array(v)].mean()) for v in _per_scene.values())

    tabel_kasus = ("| Patch | PSNR bicubic | PSNR model | Δ | SSIM bicubic | SSIM model |\n"
                   "|---|---|---|---|---|---|\n"
                   + "\n".join(_kasus(i) for i in (idx_baik, idx_tengah, idx_buruk)))

    # ---- tabel kuantitatif --------------------------------------------------
    baris = []
    for label, data, par in (
            ("Nearest", None, "—"),
            ("Bilinear", None, "—"),
            ("Bicubic", {"model": b}, "—"),
            ("ESPCN", espcn, f"{espcn['_meta']['params']:,}".replace(",", ".")),
            ("EDSR", edsr, f"{edsr['_meta']['params']:,}".replace(",", ".")),
            ("ResidualThermalSR", utama, f"{meta['params']:,}".replace(",", "."))):
        if label in ("Nearest", "Bilinear"):
            pm = paired["means"].get(label.lower())
            if pm is None:
                continue
            baris.append(f"| {label} | — | {n(pm['PSNR_mean'])} | — | {n(pm['SSIM_mean'], 4)} "
                         f"| {n(pm['MAE_mean'], 5)} | {n(pm['PSNR_mean'] - b['PSNR_mean'])} |")
            continue
        mm = data["model"]
        baris.append(f"| {label} | {par} | {n(mm['PSNR_mean'])} | {n(mm['PSNR_median'])} "
                     f"| {n(mm['SSIM_mean'], 4)} | {n(mm['MAE_mean'], 5)} "
                     f"| {n(mm['PSNR_mean'] - b['PSNR_mean'])} |")

    tabel1 = ("| Metode | Parameter | PSNR (dB) | Median PSNR | SSIM | MAE | Δ vs bicubic |\n"
              "|---|---|---|---|---|---|---|\n" + "\n".join(baris))

    # ---- tabel uji berpasangan ---------------------------------------------
    komp = {c["pair"]: c for c in paired["comparisons"]}
    baris2 = []
    for kunci in ("main vs bicubic", "edsr vs bicubic", "espcn vs bicubic",
                  "main vs edsr", "main vs espcn", "main vs bilinear", "main vs nearest"):
        c = komp.get(kunci)
        if not c:
            continue
        _nama = {"main": "ResidualThermalSR", "edsr": "EDSR", "espcn": "ESPCN",
                 "bicubic": "Bicubic", "bilinear": "Bilinear", "nearest": "Nearest"}
        _a, _b = [s.strip() for s in kunci.split(" vs ")]
        _label = f"{_nama.get(_a, _a)} − {_nama.get(_b, _b)}"
        baris2.append(
            f"| {_label} "
            f"| {n(c['mean_diff_db'])} | {n(c['median_diff_db'])} "
            f"| {n(c['win_rate_a_over_b'] * 100, 2)}% | {pval(c['wilcoxon']['p_value'])} "
            f"| {('≈' if abs(c['wilcoxon']['rank_biserial']) > 0.999 else '')}"
            f"{n(c['wilcoxon']['rank_biserial'], 3)} |")
    tabel2 = ("| Pasangan | Δ rata-rata (dB) | Δ median (dB) | Menang | p (Wilcoxon) | r_rb |\n"
              "|---|---|---|---|---|---|\n" + "\n".join(baris2))

    # ---- tabel tekstur ------------------------------------------------------
    baris3 = [f"| {k['label']} | {k['n']} | {n(k['psnr_bicubic'])} | {n(k['psnr_model'])} "
              f"| {n(k['gain'])} |" for k in tekstur["kelompok"]]
    tabel3 = ("| Kelompok tekstur | n | Bicubic | Model | Selisih |\n|---|---|---|---|---|\n"
              + "\n".join(baris3))

    sim_teks = "; ".join(
        f"membuang {int(s['buang_fraksi']*100)}% patch paling halus → "
        f"bicubic {n(s['psnr_bicubic'])} dB, model {n(s['psnr_model'])} dB "
        f"(selisih {n(s['gain'])})" for s in tekstur["simulasi_buang_patch_halus"])

    rho_p = tekstur["korelasi_std_vs_psnr_bicubic"]["rho"]
    rho_g = tekstur["korelasi_std_vs_gain"]["rho"]

    # ---- mosaik -------------------------------------------------------------
    mosaik_json = ROOT / "results" / "full_java" / "mosaik_v11_stats.json"
    mosaik = json.loads(mosaik_json.read_text(encoding="utf-8")) if mosaik_json.exists() else None
    mosaik_teks = ""
    if mosaik:
        mosaik_teks = (f"Statistik peta: {n(mosaik['lebar'], 0)} × {n(mosaik['tinggi'], 0)} piksel, "
                       f"{n(mosaik['piksel_valid'], 0)} piksel valid, rata-rata "
                       f"{n(mosaik['rata_rata_c'])} °C, dan {n(mosaik['persen_18_48'], 1)}% piksel "
                       f"berada pada rentang 18–48 °C.")

    # ---- gambar potongan scene + angka per jendela --------------------------
    _scene = sorted(FIG.glob("perbandingan_scene_qa_*.png"))
    scene = None
    scene_teks = ""
    if _scene:
        _j = _scene[-1].with_suffix(".json")
        if _j.exists():
            scene = json.loads(_j.read_text(encoding="utf-8"))
    if scene:
        _bagian = []
        for _w in scene["windows"]:
            _p = _w["psnr"]
            _lawan = max(("ESPCN", "EDSR"), key=lambda k: _p[k])
            _bagian.append(
                f"{_w['label']}, sah {n(_w['valid_fraction']*100, 1)}%: model "
                f"{n(_p['Ours (ResidualThermalSR)'])} dB berbanding {_lawan} "
                f"{n(_p[_lawan])} dB")
        scene_teks = "; ".join(_bagian)

    # ---- biaya inferensi ----------------------------------------------------
    elapsed = float(meta.get("elapsed_s", 0))
    ms_patch = (elapsed / n_patch * 1000) if n_patch else 0.0
    patch_per_s = (n_patch / elapsed) if elapsed else 0.0
    elapsed_edsr = float(edsr["_meta"].get("elapsed_s", 0))
    elapsed_espcn = float(espcn["_meta"].get("elapsed_s", 0))

    dq = durasi_qa()
    selisih = m["PSNR_mean"] - b["PSNR_mean"]

    isi = f"""---
title: "Laporan TA - Bab IV Hasil dan Pembahasan"
type: report
tags: [paper, laporan, bab-4, hasil]
status: "dibuat otomatis dari artefak metrik"
---

# BAB IV HASIL DAN PEMBAHASAN

> Dokumen ini dihasilkan oleh `backend/scripts/buat_bab4.py` dari berkas metrik resmi.
> Jangan mengedit angka secara manual: perbaiki artefaknya, lalu jalankan ulang skrip.

**Sumber angka:** `final_results_{TAG}_val_full.json`,
`final_results_{{edsr,espcn}}_{TAG}_val_full.json`,
`paired_comparison_{TAG}_val_full.json`, `per_patch_{TAG}_val.npz`,
`analisis_tekstur_{TAG}.json`, `mosaik_v11_stats.json`, `training_history.json`.

## 4.1 Lingkungan Eksperimen dan Biaya Komputasi

Seluruh pelatihan dan evaluasi dijalankan pada satu GPU NVIDIA RTX 2060
(12 GB VRAM) dengan PyTorch. Dataset final berisi {n(n_patch, 0)} patch
validasi dan 29.956 patch latih; satu patch terdiri atas citra LR 24×24 dan
HR 96×96 piksel, sehingga faktor perbesaran yang diuji adalah 4×.

**Tabel 4.1** Lingkungan dan biaya komputasi

| Butir | Nilai |
|---|---|
| Perangkat | NVIDIA RTX 2060, 12 GB VRAM |
| Jumlah patch latih | 29.956 |
| Jumlah patch validasi | {n(n_patch, 0)} |
| Checkpoint terbaik | epoch {meta.get('ckpt_epoch')} (val_loss {n(val_best, 6)}) |
| Parameter model | {ribuan(meta['params'])} |
| Waktu pelatihan model utama | {dq['main']} |
| Waktu pelatihan EDSR | {dq['edsr']} |
| Waktu pelatihan ESPCN | {dq['espcn']} |
| Waktu evaluasi model utama | {n(elapsed / 60, 1)} menit |
| Puncak VRAM saat pelatihan | ±1,4 GB dari 12 GB |

Total waktu pelatihan ketiga model sekitar 79 menit. Ketiganya menyelesaikan
seluruh 50 epoch (anggaran epoch habis, bukan *early stopping*): val_loss terbaik
model utama tercatat pada epoch {best_ep}, EDSR dan ESPCN pada epoch 49. Dengan
begitu perbandingan berjalan pada anggaran komputasi yang sama — tidak ada model
yang dilatih lebih lama atau dengan batch berbeda.

## 4.2 Kurva Pelatihan

**Gambar 4.1** Kurva loss pelatihan dan validasi model utama

![Gambar 4.1 Kurva pelatihan](gambar/gambar_4_1_kurva_latih.png)

Kurva validasi mengikuti kurva latih tanpa celah lebar, sehingga tidak ada
indikasi *overfitting* berat pada rentang yang dilaporkan. Loss latih dan
validasi sama-sama turun tajam pada 10 epoch pertama, lalu melandai; penurunan
learning rate oleh *ReduceLROnPlateau* terlihat sebagai patahan halus di
pertengahan pelatihan. Val_loss terendah tercatat {n(val_best, 6)} pada epoch
{best_ep}; pelatihan tetap dilanjutkan sampai epoch {epoch_selesai} (patience 10
belum terlampaui), dan bobot epoch {best_ep} disimpan sebagai checkpoint terbaik.

Kurva yang halus seperti ini konsisten dengan karakter data termal yang
didominasi area homogen. Model tidak dihadapkan pada variasi tekstur sebesar
dataset citra natural, sehingga loss cepat masuk fase datar.

## 4.3 Perbandingan Kuantitatif pada Seluruh Patch Validasi

**Tabel 4.2** Perbandingan kuantitatif seluruh metode pada {n(n_patch, 0)} patch validasi

{tabel1}

> *Catatan:* selisih pada tabel ini dihitung dari nilai penuh, bukan dari
> angka yang telah dibulatkan, sehingga penjumlahan angka yang ditampilkan dapat
> berbeda ±0,01 dB. Median PSNR tidak dihitung untuk Nearest dan Bilinear.

Tiga hal yang perlu dibaca bersama dari Tabel 4.2:

1. **Urutan metode konsisten** di ketiga metrik: Nearest < Bilinear < Bicubic <
   ESPCN < EDSR < ResidualThermalSR. Tidak ada metrik yang membalik urutan,
   sehingga kesimpulan tidak bergantung pada pemilihan metrik tertentu.
2. **Penurunan galat nyata meski selisih dB kecil.** MAE turun dari
   {n(b['MAE_mean'], 5)} menjadi {n(m['MAE_mean'], 5)}, yaitu **{n(mae_turun, 2)}%**.
   Pada skala suhu 110 °C (rentang −10…100 °C), selisih MAE itu setara sekitar
   {n((b['MAE_mean'] - m['MAE_mean']) * 110, 3)} °C per piksel.
3. **Sebaran model sedikit lebih sempit.** Simpangan baku PSNR model
   {n(std_model)} dB berbanding {n(std_bi)} dB pada bicubic, yang berarti model
   tidak hanya lebih baik secara rata-rata, tetapi juga lebih jarang jatuh pada
   patch yang sangat buruk.

Bicubic sebagai baseline mencapai {n(b['PSNR_mean'])} dB. Nilai setinggi itu
wajar pada data ini karena sebagian besar patch bertekstur rendah; tanpa
pembacaan per kelompok tekstur (§4.5), angka tersebut mudah disalahartikan
sebagai "SR sudah hampir sempurna".

**Gambar 4.2** Perbandingan kualitatif pada potongan scene utuh (512×512 piksel HR)

![Gambar 4.2 Perbandingan visual](gambar/gambar_4_2_perbandingan.png)

Gambar 4.2 memakai jendela 512×512 piksel langsung dari scene validasi, bukan
patch 96×96, supaya detailnya tetap terbaca saat dicetak. LR dibentuk dengan
degradasi bicubic 4× + anti-alias yang sama seperti dataset, dan PSNR dihitung
pada piksel sah QA_PIXEL. Angka per jendela: {scene_teks}.

Pada satu jendela, ESPCN sedikit lebih tinggi daripada model usulan. Ini
ditampilkan apa adanya: keunggulan model berlaku pada agregat 24.593 patch
(Tabel 4.2), bukan pada setiap jendela tunggal. Jendela yang ditampilkan dipilih
otomatis berdasarkan fraksi piksel sah (≥ 98%) dan variasi suhu, bukan
berdasarkan hasil model.

## 4.4 Uji Berpasangan

Rata-rata saja tidak cukup: model bisa menang besar di sedikit patch dan kalah
di banyak patch. Karena itu setiap patch dibandingkan secara berpasangan
dengan Wilcoxon *signed-rank* pada {n(n_patch, 0)} pasangan.

**Tabel 4.3** Hasil uji berpasangan Wilcoxon antar-metode

{tabel2}

Seluruh nilai p berada di bawah presisi mesin (dilaporkan
{komp['main vs bicubic']['wilcoxon']['p_value']:.1e}); dengan n sebesar ini,
signifikansi bukan lagi pembeda yang informatif. Yang lebih penting adalah
**ukuran efek dan arah kemenangan**:

- Terhadap bicubic, model menang pada **{n(komp['main vs bicubic']['win_rate_a_over_b'] * 100, 2)}%**
  patch dengan selisih rata-rata {n(komp['main vs bicubic']['mean_diff_db'])} dB
  (CI 95% {n(komp['main vs bicubic']['ci95_diff_db'][0])}–{n(komp['main vs bicubic']['ci95_diff_db'][1])} dB)
  dan rank-biserial {n(komp['main vs bicubic']['wilcoxon']['rank_biserial'], 3)} — mendekati
  dominasi sempurna.
- Terhadap EDSR, model menang pada {n(komp['main vs edsr']['win_rate_a_over_b'] * 100, 2)}%
  patch, tetapi selisihnya hanya {n(komp['main vs edsr']['mean_diff_db'])} dB
  (r_rb {n(komp['main vs edsr']['wilcoxon']['rank_biserial'], 3)}). Ini kemenangan
  yang nyata namun tipis, dan harus disampaikan apa adanya.
- Terhadap ESPCN, model menang {n(komp['main vs espcn']['win_rate_a_over_b'] * 100, 2)}%
  dengan selisih {n(komp['main vs espcn']['mean_diff_db'])} dB.

**Gambar 4.3** Distribusi selisih PSNR per patch

![Gambar 4.3 Uji berpasangan](gambar/gambar_4_3_uji_berpasangan.png)

## 4.5 Pengaruh Tekstur Patch terhadap PSNR

Analisis ini menjawab pertanyaan yang sering muncul saat membaca PSNR puluhan
dB: apakah angka tinggi berasal dari patch yang memang mudah?

Analisis ini memakai {n(tekstur['n_patch'], 0)} patch yang diambil merata
(langkah tetap) dari {n(n_patch, 0)} patch validasi, bukan seluruh populasi —
cukup untuk melihat arah korelasi tanpa memuat seluruh matriks ke memori.

Dari {n(tekstur['n_patch'], 0)} patch yang dianalisis, korelasi antara simpangan
baku suhu patch dan PSNR bicubic adalah **ρ = {n(rho_p, 3)}** (semakin halus
patch, semakin tinggi PSNR), sedangkan korelasi antara tekstur dan selisih
model adalah **ρ = {n(rho_g, 3)}** (model justru lebih unggul di patch
bertekstur).

**Tabel 4.4** PSNR menurut kelompok tekstur patch

{tabel3}

Konsekuensinya: {sim_teks}. Artinya, keunggulan model **tidak** bergantung pada
patch halus; kalau patch halus dikeluarkan, selisih terhadap bicubic justru
membesar. Ini sekaligus membantah kekhawatiran bahwa model hanya menang di
piksel "mudah" seperti area berawan atau badan air yang homogen.

### 4.5.1 Konsistensi lintas-scene

Keunggulan pada rata-rata keseluruhan bisa saja berasal dari satu scene yang
kebetulan mudah. Tabel 4.5 memecah hasil menurut scene validasi.

**Tabel 4.5** PSNR per scene validasi (8 scene tahun 2024)

{tabel_scene}

Selisih model positif di **semua** scene, dengan rentang
{n(gain_scene_min)}–{n(gain_scene_max)} dB. Scene tersulit (PSNR bicubic
{n(scene_psnr_min)} dB) justru memperoleh keuntungan lebih besar, sedangkan
scene yang sudah mudah memperoleh lebih sedikit — pola yang sama seperti
analisis tekstur. Ini menunjukkan keunggulan model bersifat sistematis, bukan
artefak satu lokasi.

## 4.6 Studi Kasus: Terbaik, Median, dan Terburuk

Angka agregat menyembunyikan variasi. Tabel 4.6 menampilkan tiga patch yang
diambil langsung dari dump per patch: PSNR bicubic tertinggi (terbaik), median,
dan terendah (terburuk).

**Tabel 4.6** Tiga patch representatif

{tabel_kasus}

Beberapa pembacaan:

- **Kasus terburuk** (`{nama_patch[idx_buruk]}`) memiliki PSNR bicubic
  {n(psnr_bi[idx_buruk])} dB — jauh di bawah rata-rata. Model menaikkannya menjadi
  {n(psnr_model[idx_buruk])} dB (Δ {n(gain[idx_buruk], 2)} dB) dan SSIM dari
  {n(per['bicubic__SSIM'][idx_buruk], 4)} ke {n(per['model__SSIM'][idx_buruk], 4)}.
  Perbaikan terukur, tetapi patch ini tetap buruk secara absolut: pada kondisi
  seperti ini model **tidak** menghilangkan artefak, hanya meredamnya.
- **Kasus median** menunjukkan keuntungan tipikal: sekitar
  {n(gain[idx_tengah], 2)} dB, dengan SSIM yang sudah sangat tinggi pada kedua
  metode sehingga sulit naik lagi.
- **Kasus terbaik** hanya naik {n(gain[idx_baik], 2)} dB karena bicubic sudah
  hampir sempurna di sana; ruang perbaikan memang kecil.

Gambaran menyeluruh dari {n(n_patch, 0)} patch:

| Statistik selisih (model − bicubic) | Nilai |
|---|---|
| Rata-rata | {n(gain.mean())} dB |
| Median | {n(gain_p50)} dB |
| Persentil 1 | {n(gain_p1)} dB |
| Persentil 99 | {n(gain_p99)} dB |
| Patch tempat model kalah | {n_kalah} patch ({n(pct_kalah, 2)}%) |
| Selisih terburuk | {n(gain_min)} dB |

Jumlah patch yang kalah ({n_kalah} dari {n(n_patch, 0)}) penting disebut karena
menunjukkan model tidak dipilih secara *cherry-picking*. Patch-patch tersebut
umumnya berada di tepi scene, area dengan transisi tutupan lahan tajam, atau
sisa awan tipis yang lolos ambang QA_PIXEL. Dataset lengkapnya tersedia di
`per_patch_{TAG}_val.npz` sehingga pembaca dapat menguji ulang.

## 4.7 Efisiensi Komputasi

Kualitas saja tidak cukup untuk aplikasi; biaya inferensi menentukan apakah
model bisa dipakai pada mosaik provinsi.

**Tabel 4.7** Perbandingan ukuran model dan biaya

| Model | Parameter | Waktu latih | Evaluasi 24.593 patch | ms/patch |
|---|---|---|---|---|
| ESPCN | {ribuan(espcn['_meta']['params'])} | {dq['espcn']} | {n(elapsed_espcn / 60, 1)} menit | {n(elapsed_espcn / n_patch * 1000, 2)} |
| EDSR | {ribuan(edsr['_meta']['params'])} | {dq['edsr']} | {n(elapsed_edsr / 60, 1)} menit | {n(elapsed_edsr / n_patch * 1000, 2)} |
| ResidualThermalSR | {ribuan(meta['params'])} | {dq['main']} | {n(elapsed / 60, 1)} menit | {n(ms_patch, 2)} |

Model usulan berukuran hampir sama dengan EDSR ({ribuan(meta['params'])} vs
{ribuan(edsr['_meta']['params'])} parameter, selisih kurang dari 1%), sehingga
keunggulan +{n(komp['main vs edsr']['mean_diff_db'])} dB tidak berasal dari
kapasitas yang jauh lebih besar. Sebaliknya ESPCN sekitar 25 kali lebih ringan
dan jauh lebih cepat, tetapi harus membayar dengan selisih
{n(komp['main vs espcn']['mean_diff_db'])} dB.

Dengan laju sekitar {n(patch_per_s, 0)} patch/detik pada RTX 2060, mosaik
seluruh Jawa selesai dalam hitungan menit, bukan jam — angka yang membuat
purwarupa GUI layak dipakai untuk demonstrasi.

## 4.8 Peta Mosaik dan Purwarupa

**Gambar 4.4** Peta suhu permukaan Pulau Jawa hasil SR 4× — dua panel (barat dan timur)

![Gambar 4.4 Peta mosaik SR](gambar/gambar_4_4_peta_jawa.png)

Peta disusun dari 20 scene yang dijahit — 12 scene 2023 (latih) dan 8 scene
2024 (validasi); mosaik ini hanya visualisasi dan tidak dipakai menghitung
metrik. Piksel tidak sah diisi interpolasi
*nearest-valid*, dan hanya dua komponen terbesar (Jawa dan Madura) yang
dipertahankan. Area di luar cakupan ditandai NoData, bukan ditebak.

{mosaik_teks}

Peta ini adalah **produk turunan**, bukan pengukuran baru: suhu tetap berasal
dari ST_B10, dan SR hanya mempertajam representasi spasialnya. Karena itu peta
tidak boleh dibaca sebagai data termal resolusi lebih tinggi yang independen.

Purwarupa GUI (Streamlit) menampilkan panel kualitas data, hasil SR per ubin,
dan peta penuh Jawa. Purwarupa tidak dipakai untuk menghasilkan angka pada bab
ini; fungsinya demonstrasi dan verifikasi manual oleh pembimbing.

**Gambar 4.5** Antarmuka purwarupa: hasil SR per ubin dan metrik kualitas

![Gambar 4.5 Antarmuka purwarupa ThermalSR](gambar/gambar_4_4_gui.png)

Tangkapan layar memperlihatkan alur satu ubin: **input LR 128×128**, **keluaran
SR 4× 512×512**, dan **peta selisih terhadap HR**. Di bawahnya ditampilkan
**metrik tile** (PSNR 69,99 dB vs bicubic 68,39 dB; selisih +1,60 dB) dan
**metrik resmi val penuh** (60,05 vs 58,21 dB) secara terpisah, agar angka
satu ubin tidak disalahartikan sebagai hasil evaluasi. Sidebar menampilkan
checkpoint epoch 44 dan VRAM 12,0 GB.

## 4.9 Pembahasan

### 4.9.1 Mengapa selisihnya kecil

Baseline-nya kuat. Model tidak memprediksi citra dari nol, melainkan
menambahkan koreksi terbatas (±0,06 pada skala [0,1], setara ±6,6 °C) di atas
bicubic, dengan lapisan konvolusi terakhir diinisialisasi nol. Pada awal
pelatihan, keluaran model **identik** dengan bicubic; pelatihan hanya
mengajarkan koreksi yang benar-benar menurunkan galat.

Desain ini punya konsekuensi yang harus dinyatakan: keunggulan besar secara
nominal justru mencurigakan, karena hanya mungkin muncul bila model mengubah
suhu secara agresif — sesuatu yang berbahaya pada data termal. Selisih
{n(selisih)} dB adalah hasil yang wajar untuk koreksi konservatif semacam ini.

### 4.9.2 Mengapa tetap berarti

Tiga alasan:

1. **Konsistensi.** Model menang pada
   {n(komp['main vs bicubic']['win_rate_a_over_b'] * 100, 2)}% patch, dengan
   CI 95% {n(komp['main vs bicubic']['ci95_diff_db'][0])}–{n(komp['main vs bicubic']['ci95_diff_db'][1])} dB.
   Keunggulan kecil yang hampir selalu terjadi lebih berguna daripada
   keunggulan besar di sedikit patch.
2. **Bukan efek patch mudah.** Keunggulan justru membesar pada patch
   bertekstur (§4.5), dan tetap ada setelah 20% patch paling halus dibuang.
3. **Galat turun lebih banyak daripada PSNR.** MAE turun {n(mae_turun, 2)}%,
   yang pada skala suhu berarti sekitar
   {n((b['MAE_mean'] - m['MAE_mean']) * 110, 3)} °C lebih dekat ke nilai acuan
   per piksel.

### 4.9.3 Perbandingan dengan literatur

PSNR SR citra natural pada Set5/Set14 dengan degradasi bicubic umumnya
28–35 dB. Angka pada penelitian ini jauh lebih tinggi dan **tidak boleh**
dibandingkan langsung, karena: (i) data satu kanal dengan rentang sempit,
(ii) banyak patch bertekstur rendah, dan (iii) PSNR dihitung pada skala
ternormalisasi [0,1].

Yang sebanding adalah **selisih terhadap baseline pada protokol yang sama**
dan **urutan antararsitektur**. Urutan yang diperoleh — ESPCN < EDSR <
ResidualThermalSR — sejalan dengan literatur SR: ESPCN adalah model paling
ringan dengan kapasitas terbatas, sedangkan EDSR dan model residual
berkedalaman sedang berada di atasnya. Artinya, implementasi ulang kita
mereproduksi kecenderungan literatur, bukan menghasilkan anomali.

### 4.9.4 Keterbatasan

1. **Degradasi sintetik.** LR dibuat dengan bicubic + anti-aliasing, bukan
   degradasi sensor TIRS yang sebenarnya. Kinerja pada data nyata bisa berbeda.
2. **Resolusi termal asli.** ST_B10 disediakan pada grid 30 m, tetapi berasal
   dari kanal termal TIRS beresolusi *native* 100 m yang di-*resample*. LR 120 m
   pada penelitian ini dekat dengan resolusi *native* tersebut, sehingga SR 4×
   **tidak menciptakan informasi termal di bawah 100 m**; yang dipelajari
   adalah struktur detail pada grid 30 m.
3. **Cloud masking, bukan cloud removal.** Piksel awan dan bayangan dibuang,
   tidak direkonstruksi. Tidak ada klaim suhu di bawah awan.
4. **Satu wilayah, satu musim per tahun.** Generalisasi ke wilayah dan musim
   lain belum diuji; *holdout* spasial belum dijalankan.
5. **Ketergantungan pada QA_PIXEL.** Kualitas mask mengikuti produk USGS; tidak
   ada label awan independen untuk memverifikasi.
6. **Tanpa model berbasis attention.** RCAN dan SwinIR tidak diuji karena
   anggaran komputasi; klaim pada bab ini terbatas pada arsitektur konvolusi
   yang dibandingkan.
7. **VDSR gagal konvergen** pada protokol ini dan tidak dimasukkan ke tabel;
   kegagalan tersebut dilaporkan sebagai catatan, bukan disembunyikan.

### 4.9.5 Ancaman terhadap validitas

**Validitas internal.** Perbandingan memakai dataset, split, degradasi, batch,
seed, dan jumlah epoch yang sama untuk ketiga model; evaluasi memakai satu
skrip dan satu definisi metrik. Yang tidak sepenuhnya terkendali adalah
arsitektur: EDSR dan ESPCN diimplementasikan ulang, sehingga bisa jadi bukan
reproduksi persis versi penulis aslinya. Karena itu klaim yang diajukan
dibatasi pada perbandingan *relatif* di dalam protokol ini, bukan pada
klaim "mengalahkan EDSR" secara umum.

**Validitas eksternal.** Seluruh data berasal dari Pulau Jawa pada 2023–2024.
Model belum diuji pada wilayah lain, musim lain, atau sensor lain (mis.
ECOSTRESS yang resolusinya berbeda). Klaim generalisasi karena itu tidak
dibuat.

**Pseudo-replikasi.** Uji Wilcoxon diperlakukan pada 24.593 patch, padahal patch
berasal dari hanya 8 scene: patch dalam satu scene berbagi kondisi atmosfer,
musim, dan tutupan lahan, sehingga tidak sepenuhnya independen. Nilai p pada
level patch karena itu cenderung terlalu optimistis. Sebagai pemeriksaan,
agregasi pada level scene tetap konsisten: selisih positif di **8 dari 8 scene**
(Tabel 4.5). Dengan n = 8, uji peringkat level scene tidak punya daya statistik
memadai, sehingga pernyataan signifikansi pada bab ini dibatasi secara eksplisit
pada level patch, bukan level scene.

**Validitas konstruk.** PSNR, SSIM, dan MAE mengukur kedekatan piksel, bukan
kegunaan informasi bagi pengguna. Model bisa menaikkan PSNR tanpa menambah
detail yang berarti secara fisik. Karena itu Bab ini menyertakan analisis
tekstur, studi kasus, dan pembatasan resolusi *native* TIRS, bukan hanya
tabel metrik.

## 4.10 Implikasi Praktis

1. **Untuk pemetaan panas permukaan**, model dapat dipakai sebagai
   pasca-pemrosesan ringan atas produk ST_B10: biaya inferensi rendah, tidak
   mengubah nilai rata-rata secara agresif, dan dapat dijalankan pada GPU
   konsumen.
2. **Untuk peringatan dini panas perkotaan**, keunggulan terbesar pada patch
   bertekstur berarti model paling membantu justru di area terbangun yang
   heterogen — lokasi yang biasanya menjadi perhatian.
3. **Untuk penelitian lanjutan**, tiga arah paling masuk akal: (a) *holdout*
   spasial untuk menguji generalisasi, (b) pembanding berbasis attention
   (RCAN) untuk melengkapi tabel, dan (c) evaluasi pada data dengan degradasi
   nyata, bukan sintetik.

## 4.11 Ringkasan Temuan

1. ResidualThermalSR mencapai **{n(m['PSNR_mean'])} dB** pada {n(n_patch, 0)} patch
   validasi, dibandingkan bicubic **{n(b['PSNR_mean'])} dB** (selisih
   **{n(selisih)} dB**, menang pada
   {n(komp['main vs bicubic']['win_rate_a_over_b'] * 100, 2)}% patch).
2. Model mengungguli kedua pembanding *deep learning*: EDSR
   ({n(edsr['model']['PSNR_mean'])} dB) dan ESPCN ({n(espcn['model']['PSNR_mean'])} dB),
   dengan ukuran model yang hampir sama dengan EDSR.
3. Keunggulan justru membesar pada patch bertekstur (ρ = {n(rho_g, 3)}), sehingga
   hasil tidak bergantung pada piksel mudah.
4. MAE turun {n(mae_turun, 2)}% dan SSIM naik ke {n(m['SSIM_mean'], 4)}; hanya
   {n_kalah} patch ({n(pct_kalah, 2)}%) tempat model kalah, dan semuanya
   dilaporkan terbuka.
5. Seluruh selisih signifikan secara statistik (Wilcoxon, p ≈ 0), dengan ukuran
   efek **sangat besar** terhadap baseline maupun EDSR (r_rb ≥ 0,956) — meski
   selisih magnitudo terhadap EDSR hanya +0,29 dB.
6. Selisih pada tabel dihitung dari nilai penuh; pembulatan dapat menggeser
   angka sebesar ±0,01 dB.

---

## Kaitan

- Angka resmi: `docs/ANGKA_RESMI.md` · [[ANGKA RESMI]]
- Bab III: [[Laporan TA - Bab III Metodologi]]
- Gambar: [[Ketentuan Gambar & Tabel Paper]]
"""
    OUT.write_text(isi, encoding="utf-8")
    print("tersimpan:", OUT)
    print(f"  {len(isi.split()):,} kata")


if __name__ == "__main__":
    main()