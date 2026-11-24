"""Opini kedua murah: deepseek-v4-pro membaca bundle yang sama."""
import json
import os
import urllib.request

ROOT = r"G:\TA\Anthel"
BUNDLE = os.path.join(ROOT, "results", "dokumen", "AUDIT_BUNDLE.md")
OUT = os.path.join(ROOT, "results", "dokumen", "AUDIT_DEEPSEEK_bundle.md")

PROMPT = """Kamu penguji sidang. BUNDLE AUDIT di bawah memuat seluruh fakta proyek
(abstrak, angka resmi, uji berpasangan, analisis tekstur, Bab IV, Bab V).

JANGAN meminta berkas lain, JANGAN memanggil tool, JANGAN mengarang angka.

Tugas: temukan (a) kesalahan angka, (b) klaim melampaui bukti, (c) cacat
metodologi, (d) masalah penulisan. Setiap temuan mengutip kalimat bundle.

Keluaran maks 1.000 kata:
1. VERDIKT (4 baris)
2. TABEL: ID | Tingkat | Lokasi | Kutipan | Masalah | Perbaikan (maks 12)
3. TIGA PRIORITAS
4. YANG SUDAH BENAR (maks 5)
Bahasa Indonesia.
"""


def key() -> str:
    env = os.path.join(os.environ.get("LOCALAPPDATA", ""), "hermes", ".env")
    for line in open(env, encoding="utf-8", errors="ignore"):
        if line.startswith("INFERHUB_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("key tidak ada")


isi = PROMPT + "\n\n=== BUNDLE ===\n" + open(BUNDLE, encoding="utf-8").read()
body = json.dumps({"model": "deepseek-v4-pro", "max_tokens": 16000,
                   "temperature": 0, "messages": [{"role": "user", "content": isi}]}).encode()
req = urllib.request.Request("https://api.inferhub.dev/v1/chat/completions", data=body,
                             headers={"Authorization": f"Bearer {key()}",
                                      "Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=900) as r:
    d = json.load(r)
txt = d["choices"][0]["message"].get("content") or ""
print("finish:", d["choices"][0].get("finish_reason"), "| usage:", d.get("usage"))
open(OUT, "w", encoding="utf-8").write(txt)
print(txt[:1200])