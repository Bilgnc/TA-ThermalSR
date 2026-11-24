"""Audit 3 lapis: (1) verifikasi deterministik, (2) Gemini 4 Argon, (3) Opus 5.5.

Lapis 1 menghitung ulang dari artefak (gratis, pasti). Lapis 2-3 membaca
AUDIT_BUNDLE.md tanpa akses repo/tool, supaya biaya tetap kecil.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

import numpy as np

ROOT = r"G:\TA\Anthel"
BUNDLE = os.path.join(ROOT, "results", "dokumen", "AUDIT_BUNDLE.md")
OUT_G = os.path.join(ROOT, "results", "dokumen", "AUDIT_GEMINI4ARGON_bundle.md")
OUT_O = os.path.join(ROOT, "results", "dokumen", "AUDIT_OPUS55_bundle.md")


def sh_key() -> str:
    env = os.path.join(os.environ.get("LOCALAPPDATA", ""), "hermes", ".env")
    for line in open(env, encoding="utf-8", errors="ignore"):
        if line.startswith("INFERHUB_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("key tidak ditemukan")


# ---------------------------------------------------------------- lapis 1
def verifikasi() -> list[str]:
    M = os.path.join(ROOT, "results", "metrics")
    out = []

    def cek(nama, klaim, hitung, tol=0.0):
        ok = abs(klaim - hitung) <= tol
        out.append(f"{'OK ' if ok else 'BEDA'} | {nama:34s} | klaim {klaim:,.4f} | hitung {hitung:,.4f}")
        return ok

    js = json.load(open(os.path.join(M, "final_results_qa_val_full.json"), encoding="utf-8"))
    z = np.load(os.path.join(M, "per_patch_qa_val.npz"), allow_pickle=True)
    mp, bp = z["model__PSNR"], z["bicubic__PSNR"]
    mm, bm = z["model__MAE"], z["bicubic__MAE"]

    cek("jumlah patch val", js["_meta"]["n_patches"], len(mp))
    cek("PSNR model", js["model"]["PSNR_mean"], float(mp.mean()), 1e-6)
    cek("PSNR bicubic", js["bicubic"]["PSNR_mean"], float(bp.mean()), 1e-6)
    cek("MAE model", js["model"]["MAE_mean"], float(mm.mean()), 1e-9)
    cek("MAE bicubic", js["bicubic"]["MAE_mean"], float(bm.mean()), 1e-9)
    cek("selisih PSNR", 1.832, float(mp.mean() - bp.mean()), 0.002)

    win = float((mp > bp).mean() * 100)
    out.append(f"{'OK ' if abs(win-99.96) < 0.01 else 'BEDA'} | win-rate vs bicubic              | klaim 99.9600 | hitung {win:.4f}")
    kalah = int((mp < bp).sum())
    out.append(f"{'OK ' if kalah == 10 else 'BEDA'} | jumlah patch kalah                | klaim 10 | hitung {kalah}")

    # hitung ulang Wilcoxon dari NPZ
    from scipy.stats import wilcoxon
    d = mp - bp
    st = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    out.append(f"INFO | Wilcoxon ulang                    | p={st.pvalue:.3e}")

    # kebocoran split: scene di dua split
    train = os.path.join(ROOT, "dataset", "processed", "patches_qa", "train", "hr")
    val = os.path.join(ROOT, "dataset", "processed", "patches_qa", "val", "hr")
    def scenes(folder):
        return {f.split("_r")[0] for f in os.listdir(folder) if f.endswith(".npy")}
    s_tr, s_va = scenes(train), scenes(val)
    out.append(f"{'OK ' if not (s_tr & s_va) else 'BOCOR'} | scene lintas split               | train {len(s_tr)} scene | val {len(s_va)} scene | irisan {sorted(s_tr & s_va) or 'kosong'}")

    # jumlah file vs klaim
    n_tr = len([f for f in os.listdir(train) if f.endswith(".npy")])
    out.append(f"{'OK ' if n_tr == 29956 else 'BEDA'} | patch latih (file)                | klaim 29.956 | hitung {n_tr:,}")
    return out


# ---------------------------------------------------------------- lapis 2/3
PROMPT = """Kamu penguji sidang Teknik Elektro + reviewer jurnal.

Di bawah ini BUNDLE AUDIT: seluruh fakta proyek sudah diringkas dari artefak
resmi (JSON, NPZ, dokumen). JANGAN meminta berkas lain, JANGAN memanggil tool,
JANGAN mengarang angka di luar bundle.

Tugas: temukan kesalahan angka, klaim yang melampaui bukti, cacat metodologi,
dan masalah penulisan. Setiap temuan wajib mengutip kalimat dari bundle.

Keluaran (maks 1.200 kata):
1. VERDIKT (5 baris)
2. TABEL: ID | Tingkat | Lokasi | Kutipan | Masalah | Perbaikan — maks 15 temuan
3. TIGA PRIORITAS
4. YANG SUDAH BENAR (maks 6 baris)
5. 10 PERTANYAAN PENGUJI + jawaban singkat

Aturan: angka yang tidak ada di bundle = "PERLU VERIFIKASI". Bahasa Indonesia.
"""


def panggil(model: str, isi: str, max_tok: int = 3000) -> tuple[str, float, int]:
    key = sh_key()
    body = json.dumps({"model": model, "max_tokens": max_tok, "temperature": 0,
                       "messages": [{"role": "user", "content": isi}]}).encode()
    req = urllib.request.Request("https://api.inferhub.dev/v1/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    txt = d["choices"][0]["message"].get("content") or ""
    u = d.get("usage", {})
    print(f"  {model}: {time.time()-t0:.1f}s | {u.get('total_tokens')} tok | ${u.get('cost', 0):.4f}")
    return txt, float(u.get("cost", 0)), int(u.get("total_tokens", 0))


def main() -> None:
    print("=== LAPIS 1: verifikasi deterministik ===")
    hasil = verifikasi()
    print("\n".join(hasil))
    bundle = open(BUNDLE, encoding="utf-8").read()
    total = 0.0

    print("\n=== LAPIS 2: gemini-4-argon ===")
    g, c1, _ = panggil("ag/gemini-4-argon", PROMPT + "\n\n=== BUNDLE ===\n" + bundle)
    total += c1
    open(OUT_G, "w", encoding="utf-8").write(g)
    print(g[:700])

    print("\n=== LAPIS 3: claude-opus-5-5 (dengan temuan Gemini) ===")
    lanjut = (PROMPT + "\n\n=== BUNDLE ===\n" + bundle +
              "\n\n=== TEMUAN GEMINI SEBELUMNYA (nilai ulang; tanda yang tidak terbukti) ===\n" + g[:6000])
    o, c2, _ = panggil("cc/claude-opus-5-5", lanjut)
    total += c2
    open(OUT_O, "w", encoding="utf-8").write(o)
    print(o[:700])

    print(f"\nTOTAL biaya: ${total:.4f}")
    print("laporan:", OUT_G, "|", OUT_O)


if __name__ == "__main__":
    main()