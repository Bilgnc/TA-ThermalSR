"""Penjaga: setiap import pihak ketiga harus tercakup requirements.txt.

Bug yang dijaga (2026-11-25):
  * `earthengine-api` diimpor 3 skrip aktif tetapi tidak ada di requirements.txt —
    mengikuti README (`pip install -r requirements.txt`) lalu menjalankan skrip
    GEE berakhir `ImportError: No module named 'ee'`.
  * `psutil` diimpor `frontend/app.py` untuk membaca RAM. Ketiadaannya membuat
    `render_guard()` mengembalikan True ("pemeriksaan dilewati"), sehingga render
    mosaik yang butuh ± 6,7 GB tetap dijalankan dan OOM — tepat pada laptop
    sidang yang justru perlu dijaga.
  * `scikit-learn` terdaftar padahal tidak diimpor di mana pun.

Torch dikecualikan karena sengaja dipasang terpisah dari index CUDA
(lihat komentar di requirements.txt dan `setup_env.bat`).
"""
from __future__ import annotations

import ast
import os
import re
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# modul Python -> nama paket di PyPI
PETA = {
    "numpy": "numpy",
    "scipy": "scipy",
    "skimage": "scikit-image",
    "PIL": "Pillow",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "yaml": "pyyaml",
    "tqdm": "tqdm",
    "psutil": "psutil",
    "rasterio": "rasterio",
    "xarray": "xarray",
    "netCDF4": "netCDF4",
    "ee": "earthengine-api",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "pytest": "pytest",
    "docx": "python-docx",
    "reportlab": "reportlab",
    "pypdf": "pypdf",
    "win32com": "pywin32",
    "pythoncom": "pywin32",
    "torch": "torch",
    "torchvision": "torchvision",
}
# dipasang terpisah dari index CUDA, bukan lewat requirements.txt
DIKECUALIKAN = {"torch", "torchvision"}
# modul internal proyek / skrip saudara yang saling mengimpor
INTERNAL = {
    "src", "backend", "frontend", "tests", "models", "inference",
    "data", "evaluation", "training", "utils",
    "download_from_drive_ee", "preprocess_java_patches",
}


def _imports(path: str) -> set[str]:
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    except SyntaxError:
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def _dipakai() -> dict[str, list[str]]:
    hasil: dict[str, list[str]] = {}
    for sub in ("backend", "frontend", "tests"):
        for dirpath, dirnames, filenames in os.walk(os.path.join(PROJECT_ROOT, sub)):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                for mod in _imports(p):
                    if mod in sys.stdlib_module_names or mod in INTERNAL:
                        continue
                    hasil.setdefault(mod, []).append(
                        os.path.relpath(p, PROJECT_ROOT).replace("\\", "/"))
    return hasil


def _terdaftar() -> set[str]:
    txt = open(os.path.join(PROJECT_ROOT, "requirements.txt"), encoding="utf-8").read()
    return {
        m.group(1).lower()
        for m in re.finditer(r"^([A-Za-z][A-Za-z0-9._-]*)", txt, re.M)
    }


def test_semua_import_pihak_ketiga_ada_di_requirements():
    terdaftar = _terdaftar()
    hilang = []
    for mod, files in _dipakai().items():
        if mod in DIKECUALIKAN:
            continue
        paket = PETA.get(mod)
        if paket is None:
            # modul tak dikenal: jangan gagal keras, tapi harus terlihat
            hilang.append((mod, "TIDAK ADA di PETA test — tambahkan pemetaannya", files[:2]))
            continue
        if paket.lower() not in terdaftar:
            hilang.append((mod, paket, files[:3]))
    assert not hilang, "import tanpa entri requirements.txt:\n" + "\n".join(
        f"  {m} -> {p}  (dipakai: {', '.join(f)})" for m, p, f in hilang)


def test_tidak_ada_paket_terdaftar_yang_tidak_dipakai():
    """Paket di requirements.txt harus benar-benar diimpor (kecuali pengecualian).

    `pandas` hanya dipakai notebook; `pywin32` dipakai lewat win32com/pythoncom.
    """
    dikecualikan = {"pywin32", "pandas"}
    dipakai = {PETA[m].lower() for m in _dipakai() if m in PETA}
    mubazir = sorted(_terdaftar() - dipakai - dikecualikan)
    assert not mubazir, f"paket terdaftar tetapi tidak diimpor: {mubazir}"


@pytest.mark.parametrize("paket", ["earthengine-api", "psutil", "plotly"])
def test_paket_kritis_terdaftar(paket):
    """Tiga paket yang pernah hilang dari requirements.txt."""
    assert paket.lower() in _terdaftar(), f"{paket} hilang dari requirements.txt"


def test_python_requires_minimal_310():
    """Enam modul memakai sintaks `X | None` di anotasi tanpa future-import.

    Anotasi dievaluasi saat impor, sehingga Python 3.9 gagal dengan
    `TypeError: unsupported operand type(s) for |`.
    """
    src = open(os.path.join(PROJECT_ROOT, "setup.py"), encoding="utf-8").read()
    m = re.search(r'python_requires\s*=\s*["\']>=?(\d+)\.(\d+)', src)
    assert m, "python_requires tidak ditemukan di setup.py"
    mayor, minor = int(m.group(1)), int(m.group(2))
    assert (mayor, minor) >= (3, 10), f"setup.py menyatakan >={mayor}.{minor}, seharusnya >=3.10"


def test_pytest_tidak_mengoleksi_folder_gitignored():
    """`testpaths` tidak boleh menunjuk folder yang di-.gitignore.

    Sebelumnya `testpaths = tests legacy`, sementara `legacy/` ada di .gitignore —
    pada salinan bersih pytest mengoleksi 307 tes, bukan 309, sehingga angka
    "N passed" di laporan tidak dapat direproduksi.
    """
    ini = open(os.path.join(PROJECT_ROOT, "pytest.ini"), encoding="utf-8").read()
    m = re.search(r"^testpaths\s*=\s*(.+)$", ini, re.M)
    assert m, "testpaths tidak ada di pytest.ini"
    paths = m.group(1).split()
    assert paths == ["tests"], f"testpaths = {paths}, seharusnya hanya ['tests']"
