"""Test cakupan wilayah studi (Pulau Jawa) pada validator."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.upload_validator import java_overlap_fraction
from types import SimpleNamespace

# Batas Jawa: lon 105..115, lat -9..-5.4

TEST_CASES = [
    ("Bandung", SimpleNamespace(left=107.55, bottom=-6.95, right=107.65, top=-6.85), 1.0),
    ("Jakarta", SimpleNamespace(left=106.75, bottom=-6.3, right=106.85, top=-6.1), 1.0),
    ("Surabaya", SimpleNamespace(left=112.65, bottom=-7.35, right=112.75, top=-7.15), 1.0),
    ("Madura", SimpleNamespace(left=113.3, bottom=-7.0, right=113.7, top=-6.8), 1.0),
    ("Sumatra", SimpleNamespace(left=102.0, bottom=-3.0, right=103.0, top=-2.0), 0.0),
    ("Kalimantan", SimpleNamespace(left=117.0, bottom=-2.0, right=118.0, top=-1.0), 0.0),
    ("Bali", SimpleNamespace(left=115.0, bottom=-8.5, right=116.0, top=-7.5), 0.0),
    ("Papua", SimpleNamespace(left=138.0, bottom=-5.0, right=141.0, top=-3.0), 0.0),
    ("Utara Jawa", SimpleNamespace(left=107.0, bottom=-4.0, right=108.0, top=-3.0), 0.0),
    ("Batas timur", SimpleNamespace(left=114.5, bottom=-7.5, right=115.5, top=-6.5), 0.5),
    ("Batas utara", SimpleNamespace(left=107.0, bottom=-5.9, right=108.0, top=-4.9), 0.5),
]


def test_java_coverage():
    """Cek deteksi wilayah di dalam/luar/sebagian Jawa."""
    errors = []
    for name, bounds, expected in TEST_CASES:
        result = java_overlap_fraction(bounds)
        tolerance = 0.05 if 0 < expected < 1 else 0.01
        if abs(result - expected) >= tolerance:
            errors.append(f"{name}: hasil {result*100:.1f}%, harapan {expected*100:.1f}%")

    assert not errors, "GAGAL:\n" + "\n".join(errors)


if __name__ == "__main__":
    test_java_coverage()
    print(f"✓ {len(TEST_CASES)} test OK")
