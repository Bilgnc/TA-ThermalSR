r"""PAKET_cek_cepat.py - pemeriksaan mandiri paket demo (tanpa internet).

Dijalankan otomatis oleh setup_demo.bat; bisa juga dijalankan manual:
    PYTHON\python.exe PAKET_cek_cepat.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
HASIL = []
GAGAL = []


def cek(nama, fn):
    try:
        pesan = fn()
        HASIL.append(f"  OK      {nama}: {pesan}")
    except Exception as exc:                                  # noqa: BLE001
        GAGAL.append(f"  GAGAL   {nama}: {type(exc).__name__}: {exc}")


def _py():
    return f"Python {sys.version.split()[0]} ({sys.executable})"


def _torch():
    import torch
    return f"torch {torch.__version__} (CUDA: {torch.cuda.is_available()})"


def _libs():
    import numpy, streamlit, plotly, rasterio              # noqa: E401
    from PIL import Image                                  # noqa: F401
    import skimage                                         # noqa: F401
    return (f"numpy {numpy.__version__} | streamlit {streamlit.__version__} | "
            f"plotly {plotly.__version__} | rasterio {rasterio.__version__}")


def _checkpoint():
    import torch
    p = os.path.join(ROOT, "outputs", "checkpoints", "best_model.pth")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    meta = ck.get("_meta") or {}
    epoch = meta.get("epoch", ck.get("epoch", "?"))
    val = meta.get("val_loss")
    # riwayat latihan disimpan berbentuk kolom (dict berisi list)
    hj = os.path.join(ROOT, "outputs", "checkpoints", "training_history.json")
    hist = ""
    if os.path.exists(hj):
        h = json.load(open(hj, encoding="utf-8"))
        vl = h.get("val_loss") or []
        if vl:
            best = min(vl)
            hist = f" | riwayat {len(vl)} epoch, val_loss terbaik {best:.6f} (epoch {vl.index(best)+1})"
    return (f"best_model.pth terbaca | epoch {epoch} | "
            f"val_loss {'-' if val is None else round(val, 6)} | {n:,} angka parameter"
            + (f"{hist}" if hist else ""))


def _bundle():
    p = os.path.join(ROOT, "demo_bundle", "manifest.json")
    man = json.load(open(p, encoding="utf-8"))
    file_n = [f for _, _, fs in os.walk(os.path.join(ROOT, "demo_bundle")) for f in fs]
    return f"demo_bundle/manifest.json OK | {len(file_n)} berkas aset"


def _gui_import():
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    from src.models.residual_thermal_sr import build_model    # noqa: F401
    from src.evaluation.evaluator import calculate_metrics    # noqa: F401
    return "modul src/ (model, evaluator) bisa diimpor"


def _metrics():
    # Protokol bicubic (2026-10-29) lebih dulu; nama lama hanya cadangan.
    p = os.path.join(ROOT, "results", "metrics", "final_results_qa_val_full.json")
    if not os.path.exists(p):
        p = os.path.join(ROOT, "results", "metrics", "final_results_bicubic_val_full.json")
    if not os.path.exists(p):
        p = os.path.join(ROOT, "results", "metrics", "final_results_val_full.json")
    d = json.load(open(p, encoding="utf-8"))
    return (f"metrik resmi OK | PSNR model {d['model']['PSNR_mean']:.2f} dB "
            f"vs bicubic {d['bicubic']['PSNR_mean']:.2f} dB")


def _statis():
    n = sum(len(fs) for _, _, fs in os.walk(os.path.join(ROOT, "LIHAT_HASIL")))
    return f"LIHAT_HASIL (cadangan tanpa Python): {n} berkas"


print("=" * 62)
print(" PEMERIKSAAN PAKET DEMO TA - THERMAL SUPER RESOLUTION")
print("=" * 62)
for nama, fn in (("Python portabel", _py), ("Pustaka wajib", _libs), ("torch", _torch),
                 ("Checkpoint model", _checkpoint), ("Aset demo", _bundle),
                 ("Modul proyek", _gui_import), ("Metrik resmi", _metrics),
                 ("Cadangan statis", _statis)):
    cek(nama, fn)
print("\n".join(HASIL))
if GAGAL:
    print("\n".join(GAGAL))
    print(f"\nHASIL: {len(GAGAL)} pemeriksaan GAGAL - jalankan setup_demo.bat lagi.")
    sys.exit(1)
print("\nHASIL: SEMUA SIAP. Lanjut klik dua kali run_demo.bat")
sys.exit(0)
