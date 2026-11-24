from setuptools import setup, find_packages

setup(
    name="thermal_sr",
    version="0.2.0",
    description="Thermal Image Super Resolution - Thesis Project",
    packages=find_packages(where="backend"),
    package_dir={"": "backend"},
    python_requires=">=3.9",
)
