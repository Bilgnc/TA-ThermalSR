"""Uji paritas konstanta GUI dengan config pelatihan.

Bug yang dijaga: GUI pernah memakai `TEMP_MAX = 90` sementara pelatihan &
evaluasi resmi memakai `temp_max = 100` (configs/exp_001.yaml). Akibatnya
normalisasi/denormalisasi di demo memakai rentang berbeda -> input model di luar
distribusi latih dan suhu yang ditampilkan meleset sekitar 9%
(30 C terbaca ~27 C).
"""
from __future__ import annotations

import ast
import os
import re

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP = os.path.join(ROOT, "frontend", "app.py")
CFG = os.path.join(ROOT, "configs", "exp_001.yaml")


def _konstanta_app() -> dict[str, float]:
    tree = ast.parse(open(APP, encoding="utf-8").read())
    nilai = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t, v = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            t, v = node.target, node.value          # TEMP_MIN: float = -10.0
        else:
            continue
        if not isinstance(t, ast.Name):
            continue
        # `-10.0` di AST berupa UnaryOp(USub, Constant), bukan Constant
        if isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.USub) \
                and isinstance(v.operand, ast.Constant):
            nilai[t.id] = -v.operand.value
        elif isinstance(v, ast.Constant):
            nilai[t.id] = v.value
    return nilai


def test_skala_suhu_gui_sama_dengan_config():
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))["data"]
    app = _konstanta_app()
    assert app["TEMP_MIN"] == cfg["temp_min"], (
        f"GUI TEMP_MIN={app['TEMP_MIN']} != config {cfg['temp_min']}")
    assert app["TEMP_MAX"] == cfg["temp_max"], (
        f"GUI TEMP_MAX={app['TEMP_MAX']} != config {cfg['temp_max']}")


def test_scale_factor_gui_sama_dengan_config():
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))["data"]
    app = _konstanta_app()
    assert app["SCALE_FACTOR"] == cfg["upscale_factor"]


def test_evaluate_final_memakai_rentang_config():
    """Skrip evaluasi resmi tidak boleh punya rentang sendiri yang berbeda."""
    src = open(os.path.join(ROOT, "backend", "scripts", "evaluate_final.py"),
               encoding="utf-8").read()
    m = re.search(r"temp_min=([-\d.]+),\s*temp_max=([-\d.]+)", src)
    assert m, "pola temp_min/temp_max tidak ditemukan di evaluate_final.py"
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))["data"]
    assert float(m.group(1)) == cfg["temp_min"]
    assert float(m.group(2)) == cfg["temp_max"]