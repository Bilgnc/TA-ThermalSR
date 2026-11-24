"""Bangun PROGRAM_BUNDLE.md: kode inti + konfigurasi + hasil tes dalam satu berkas.

Tujuan: model auditor bisa memeriksa kebenaran program TANPA membuka repo
(menghindari puluhan tool call yang mahal).
"""
from __future__ import annotations

import ast
import os
import subprocess

ROOT = r"G:\TA\Anthel"
OUT = os.path.join(ROOT, "results", "dokumen", "PROGRAM_BUNDLE.md")
MAX_LINES_PER_UNIT = 400

# (berkas, [nama fungsi/kelas], catatan)
UNITS = [
    ("backend/src/data/cloud_masking.py",
     ["CloudMaskConfig", "decode_qa_pixel", "build_landsat_c2_valid_mask"],
     "Dekode QA_PIXEL Collection 2 -> mask valid. Bit 0-4 = fill/cloud/shadow/cirrus."),
    ("backend/src/data/preprocessing.py",
     ["landsat_dn_to_celsius", "normalize_image", "make_lr"],
     "Konversi DN->C, normalisasi [-10,100]C, dan degradasi LR (bicubic + anti-alias)."),
    ("backend/src/models/residual_thermal_sr.py",
     ["ResidualBlock", "ResidualThermalSR", "ThermalSRLoss"],
     "Model utama: 8 blok residual, PixelShuffle, head nol, clamp 0,06*tanh."),
    ("backend/src/evaluation/evaluator.py",
     ["masked_metrics", "calculate_metrics"],
     "PSNR/SSIM/MAE berbasis mask; data_range=1.0."),
    ("backend/src/data/cached_dataset.py",
     ["PackedPatchDataset"],
     "Dataset terkemas (satu .npy per split) untuk I/O cepat."),
    ("backend/scripts/preprocess_java_patches.py",
     ["extract_patches_from_scene"],
     "Potong scene -> patch 96x96, ambang >=80% piksel sah."),
    ("backend/scripts/evaluate_final.py",
     ["main"],
     "Evaluasi val penuh + sidecar provenance."),
    ("backend/scripts/paired_comparison.py",
     ["wilcoxon", "paired_summary"],
     "Uji Wilcoxon berpasangan, CI bootstrap, win-rate, rank-biserial."),
    ("backend/scripts/inference_full_java.py",
     ["process_scene", "make_mosaic"],
     "Inferensi per tile 512 + mosaik."),
]


def _segments(path: str) -> dict[str, tuple[int, int]]:
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = (node.lineno, node.end_lineno)
    return out


def unit_block(rel: str, names: list[str], note: str) -> str:
    path = os.path.join(ROOT, rel)
    src = open(path, encoding="utf-8").read().splitlines()
    seg = _segments(path)
    parts = [f"### `{rel}`", f"*{note}*", ""]
    for name in names:
        if name not in seg:
            parts.append(f"*(fungsi `{name}` tidak ditemukan)*\n")
            continue
        a, b = seg[name]
        if b - a > MAX_LINES_PER_UNIT:
            b = a + MAX_LINES_PER_UNIT
        body = "\n".join(src[a - 1:b])
        parts.append(f"```python\n# {rel}:{a}-{b}\n{body}\n```\n")
    return "\n".join(parts)


def trainer_block() -> str:
    """Ambil dua potongan penting dari train_model: hitung loss dan early stopping."""
    path = os.path.join(ROOT, "backend/src/training/trainer.py")
    lines = open(path, encoding="utf-8").read().splitlines()
    src = "\n".join(lines)
    i_loss = src.index("loss = criterion(")
    a = src[:i_loss].count("\n") + 1
    i_stop = src.index("patience")
    c = src[:i_stop].count("\n") + 1
    blok1 = "\n".join(lines[a - 8:a + 40])
    blok2 = "\n".join(lines[max(0, c - 25):c + 25])
    return (
        "### `backend/src/training/trainer.py` (potongan)\n"
        "*Loop pelatihan: hitung loss pada piksel sah, backward, AMP, dan early stopping.*\n\n"
        f"```python\n# trainer.py:{a-8}-{a+40}\n{blok1}\n```\n\n"
        f"```python\n# trainer.py:{max(1,c-25)}-{c+25}\n{blok2}\n```\n"
    )


def render_block() -> str:
    path = os.path.join(ROOT, "backend/scripts/render_java_v5.py")
    lines = open(path, encoding="utf-8").read().splitlines()
    keep = [i for i, ln in enumerate(lines)
            if any(k in ln for k in ("distance_transform_edt", "label(", "keep", "components",
                                     "interpolat", "np.where(np.isnan", "peta_java_sr_v"))]
    if not keep:
        return ""
    a, b = max(0, min(keep) - 12), min(len(lines), max(keep) + 12)
    return ("### `backend/scripts/render_java_v5.py` (potongan)\n"
            "*Pengisian celah/outlier dengan nearest-valid dan pemilihan komponen terbesar.*\n\n"
            f"```python\n# render_java_v5.py:{a+1}-{b}\n" + "\n".join(lines[a:b]) + "\n```\n")


def gui_block() -> str:
    path = os.path.join(ROOT, "frontend/app.py")
    src = open(path, encoding="utf-8").read()
    lines = src.splitlines()
    idx = [i for i, ln in enumerate(lines)
           if "cloud_qc_frac_teramati" in ln or "_pilih_ckpt" in ln or "path_metrik_resmi" in ln]
    if not idx:
        return ""
    a, b = max(0, min(idx) - 10), min(len(lines), max(idx) + 25)
    # jaga agar potongan tidak melebar ke seluruh berkas
    b = min(b, a + 110)
    return ("### `frontend/app.py` (potongan)\n"
            "*Gerbang QC dan pemilihan checkpoint/metrik otomatis.*\n\n"
            f"```python\n# app.py:{a+1}-{b}\n" + "\n".join(lines[a:b]) + "\n```\n")


def pytest_summary() -> str:
    try:
        r = subprocess.run([os.path.join(ROOT, ".venv", "Scripts", "python.exe"), "-m", "pytest", "-q",
                            "--tb=no", "-p", "no:cacheprovider"],
                           cwd=ROOT, capture_output=True, text=True, timeout=1500)
        tail = (r.stdout or "").strip().splitlines()
        baris = [x for x in tail if "passed" in x or "failed" in x or "error" in x]
        return baris[-1] if baris else "tidak terbaca"
    except Exception as e:  # noqa: BLE001
        return f"pytest gagal dijalankan: {e}"


def main() -> None:
    config = open(os.path.join(ROOT, "configs/exp_001.yaml"), encoding="utf-8").read()
    bagian = [
        "# PROGRAM BUNDLE — Thermal SR (kode inti, tanpa repo)\n",
        "> Berkas ini memuat kode dan konfigurasi asli yang dipotong apa adanya.\n"
        "> Nomor baris mengacu pada berkas aslinya. Tidak perlu membuka repo.\n",
        "## 1. Invarian yang harus benar\n",
        "1. Mask QA_PIXEL dipakai di praproses, loss, dan metrik.\n"
        "2. Normalisasi [0,1] dari rentang −10…100 °C; `data_range = 1.0`.\n"
        "3. LR dibuat `make_lr` (bicubic + anti-alias), bukan subsampling titik.\n"
        "4. Split per tahun: latih 2023 (29.956 patch), validasi 2024 (24.593).\n"
        "5. Keluaran model = bicubic + 0,06·tanh(·), head terakhir diinisialisasi nol.\n"
        "6. Metrik hanya pada piksel sah; NaN tidak boleh masuk rata-rata.\n",
        "## 2. Konfigurasi eksperimen (`configs/exp_001.yaml`)\n",
        "```yaml\n" + config.strip() + "\n```\n",
        "## 3. Kode inti\n",
    ]
    for rel, names, note in UNITS:
        bagian.append(unit_block(rel, names, note))
    bagian.append(trainer_block())
    bagian.append(render_block())
    bagian.append(gui_block())
    bagian.append("## 4. Hasil pengujian\n")
    bagian.append(f"```\npytest -q: {pytest_summary()}\n```\n")
    bagian.append("## 5. Angka acuan (untuk cek konsistensi)\n")
    bagian.append(
        "- PSNR: bicubic 58,214 · ESPCN 58,827 · EDSR 59,756 · model 60,046 (+1,832)\n"
        "- MAE: 0,001663 → 0,001282 (−22,89%)\n"
        "- Win-rate vs bicubic 99,96% (10 patch kalah); vs EDSR 92,09%; vs ESPCN 99,89%\n"
        "- Parameter: 1.182.913 · 1.191.568 · 47.824\n"
        "- Waktu latih: 35,1 / 36,6 / 7,2 menit; evaluasi 9,9 menit\n"
    )
    open(OUT, "w", encoding="utf-8").write("\n".join(bagian))
    isi = open(OUT, encoding="utf-8").read()
    print(f"tersimpan: {OUT}")
    print(f"ukuran: {len(isi)/1024:.1f} KB ≈ {len(isi)//4:,} token")


if __name__ == "__main__":
    main()