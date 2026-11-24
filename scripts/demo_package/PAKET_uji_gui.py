"""Uji mode demo paket: jalankan skrip GUI lewat Streamlit AppTest (tanpa browser).

Dipanggil dengan Python portabel paket:
    PYTHON\\python.exe PAKET_uji_gui.py
"""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["DEMO_MODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, os.path.join(ROOT, "backend"))

from streamlit.testing.v1 import AppTest   # noqa: E402

app = os.path.join(ROOT, "frontend", "app.py")
print(f"AppTest: {app}")
try:
    at = AppTest.from_file(app, default_timeout=180).run()
    err = list(at.exception)
    if err:
        print(f"GAGAL: {len(err)} exception saat menjalankan GUI")
        for e in err[:4]:
            print("  -", str(e.value)[:400])
        sys.exit(1)
    judul = [t.value for t in at.title]
    tab = [t.label for t in at.tabs] if hasattr(at, "tabs") else []
    print(f"OK: GUI berjalan tanpa exception | {len(judul)} judul | {len(tab)} tab")
    if judul:
        print("   judul halaman:", judul[0][:90])
    metrik = [m.label for m in at.metric] if hasattr(at, "metric") else []
    print(f"   metrik tampil: {len(metrik)}" + (f" (mis. {metrik[:3]})" if metrik else ""))
    print("   penanda demo mode terdeteksi:", any(
        "demo" in str(t.value).lower() for t in at.markdown))
except Exception:
    print("GAGAL saat AppTest:")
    traceback.print_exc()
    sys.exit(1)
sys.exit(0)