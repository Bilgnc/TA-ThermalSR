from setuptools import setup, find_packages

setup(
    name="thermal_sr",
    version="0.2.0",
    description="Thermal Image Super Resolution - Thesis Project",
    packages=find_packages(where="backend"),
    package_dir={"": "backend"},
    # >=3.10, bukan 3.9: enam modul memakai sintaks union PEP 604 (`X | None`)
    # pada anotasi fungsi TANPA `from __future__ import annotations`, sehingga
    # anotasi dievaluasi saat impor dan gagal di Python 3.9
    # (TypeError: unsupported operand type(s) for |).
    # Berkas: preprocessing.py, cached_dataset.py, java_dataset.py,
    # evaluator.py, preprocess_java_patches.py, frontend/app.py
    python_requires=">=3.10",
)
