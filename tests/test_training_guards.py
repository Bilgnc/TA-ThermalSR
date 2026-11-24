"""Test pengaman training: AMP, anti-timpa checkpoint, dan jalur vault.

Latar belakang nyata: sebuah run uji 1 epoch menimpa `best_model.pth` (epoch 38)
karena `training_history.json` dianggap stale → `best_val_loss = inf` → epoch
pertama langsung dianggap terbaik. Test di sini mengunci perbaikan itu.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND)

from src.training.trainer import _read_previous_best, save_checkpoint, train_model  # noqa: E402


def _sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# --------------------------------------------------------------------------- #
#  1. _read_previous_best — dasar pengaman anti-timpa
# --------------------------------------------------------------------------- #
def test_read_previous_best_dari_meta_checkpoint(tmp_path):
    ckpt = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {},
                "epoch": 38, "config": {},
                "_meta": {"val_loss": 0.002818, "epoch": 38}}, ckpt)
    assert _read_previous_best(str(tmp_path)) == pytest.approx(0.002818)


def test_read_previous_best_dari_history_stale(tmp_path):
    """Tanpa _meta, nilai tetap terbaca dari history (walau tidak sinkron ckpt)."""
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {},
                "epoch": 40, "config": {}}, tmp_path / "best_model.pth")
    (tmp_path / "training_history.json").write_text(json.dumps(
        {"epoch": [1, 2, 3], "val_loss": [0.004, 0.002918, 0.003]}))
    assert _read_previous_best(str(tmp_path)) == pytest.approx(0.002918)


def test_read_previous_best_kosong(tmp_path):
    assert _read_previous_best(str(tmp_path)) is None


def test_read_previous_best_meta_rusak_tidak_crash(tmp_path):
    (tmp_path / "best_model.pth").write_bytes(b"bukan file torch")
    (tmp_path / "training_history.json").write_text("{ bukan json }")
    assert _read_previous_best(str(tmp_path)) is None


# --------------------------------------------------------------------------- #
#  2. save_checkpoint menulis _meta (bahan baca _read_previous_best)
# --------------------------------------------------------------------------- #
def test_save_checkpoint_menyimpan_meta(tmp_path):
    model = torch.nn.Conv2d(1, 1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_checkpoint(model, opt, 38, {}, str(tmp_path), filename="best_model.pth",
                    meta={"val_loss": 0.002818, "is_best": True})
    d = torch.load(str(tmp_path / "best_model.pth"), map_location="cpu",
                   weights_only=False)
    assert d["_meta"]["val_loss"] == pytest.approx(0.002818)
    assert _read_previous_best(str(tmp_path)) == pytest.approx(0.002818)


# --------------------------------------------------------------------------- #
#  3. AMP: jalan di CPU (nonaktif otomatis) dan menulis _meta
# --------------------------------------------------------------------------- #
def _tiny_loaders(tmp_path):
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    lr = torch.rand(4, 1, 24, 24)
    hr = torch.rand(4, 1, 96, 96)
    ds = TensorDataset(lr, hr)
    return (DataLoader(ds, batch_size=2), DataLoader(ds, batch_size=2))


def test_train_model_amp_di_cpu_tetap_jalan(tmp_path):
    from src.models.residual_thermal_sr import ResidualThermalSR
    from src.utils.reproducibility import set_global_seed

    set_global_seed(0)
    model = ResidualThermalSR(in_channels=1, num_blocks=1, features=8,
                              upscale_factor=4)
    train_loader, val_loader = _tiny_loaders(tmp_path)
    model, history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        epochs=1, lr=1e-3, checkpoint_dir=str(tmp_path),
        config_path=os.path.join(PROJECT_ROOT, "configs", "exp_001.yaml"),
        patience=5, seed=0, amp=True, metric_subset=1,
    )
    assert len(history["val_loss"]) == 1
    assert np.isfinite(history["train_loss"][0])
    assert np.isfinite(history["val_loss"][0])
    # checkpoint terbaik membawa _meta (dasar pengaman))
    d = torch.load(str(tmp_path / "best_model.pth"), map_location="cpu",
                   weights_only=False)
    assert "_meta" in d and d["_meta"]["val_loss"] == pytest.approx(
        history["val_loss"][0], rel=1e-6)


def test_train_model_amp_false_tetap_kompatibel(tmp_path):
    from src.models.residual_thermal_sr import ResidualThermalSR

    model = ResidualThermalSR(in_channels=1, num_blocks=1, features=8,
                              upscale_factor=4)
    train_loader, val_loader = _tiny_loaders(tmp_path)
    _, history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        epochs=1, lr=1e-3, checkpoint_dir=str(tmp_path),
        config_path=os.path.join(PROJECT_ROOT, "configs", "exp_001.yaml"),
        patience=5, seed=0, amp=False, metric_subset=1,
    )
    assert np.isfinite(history["val_loss"][0])


# --------------------------------------------------------------------------- #
#  4. Guard script: run pendek tidak boleh menimpa checkpoint resmi
# --------------------------------------------------------------------------- #
def _run_script(*extra, timeout=180):
    return subprocess.run(
        [sys.executable, "-u", os.path.join(BACKEND, "scripts", "train_exp_001.py"),
         *extra],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout,
    )


def test_script_menolak_run_pendek_di_folder_checkpoint_berisi_best(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    best = ckpt_dir / "best_model.pth"
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {},
                "epoch": 38, "config": {}, "_meta": {"val_loss": 0.002818}}, best)
    before = _sha(str(best))

    res = _run_script("--epochs", "1", "--checkpoint-dir", str(ckpt_dir))

    assert res.returncode == 2, res.stdout[-500:]
    assert "DIBATALKAN" in res.stdout
    assert _sha(str(best)) == before, "checkpoint lama berubah — guard gagal"


def test_script_tidak_diblokir_bila_folder_checkpoint_kosong(tmp_path):
    """Folder tanpa best_model.pth → lanjut (gagal di tahap data, bukan guard)."""
    ckpt_dir = tmp_path / "checkpoints_kosong"
    ckpt_dir.mkdir()
    empty_data = tmp_path / "patches_kosong"
    (empty_data / "train").mkdir(parents=True)

    res = _run_script("--epochs", "1", "--checkpoint-dir", str(ckpt_dir),
                      "--data-dir", str(empty_data))

    assert res.returncode != 2, res.stdout[-500:]
    assert "DIBATALKAN" not in res.stdout


def test_script_pembanding_menolak_run_pendek(tmp_path):
    """Model pembanding (train_comparison_models.py) punya pengaman yang sama."""
    out = tmp_path / "cmp_espcn"
    out.mkdir()
    best = out / "best_model.pth"
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {},
                "epoch": 48, "config": {}, "_meta": {"val_loss": 0.002823}}, best)
    before = _sha(str(best))

    res = subprocess.run(
        [sys.executable, "-u", os.path.join(BACKEND, "scripts",
                                            "train_comparison_models.py"),
         "--arch", "espcn", "--epochs", "1", "--out-dir", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=240)

    assert res.returncode == 2, res.stdout[-600:]
    assert "DIBATALKAN" in res.stdout
    assert _sha(str(best)) == before


def test_script_menerima_allow_overwrite(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {},
                "epoch": 38, "config": {}}, ckpt_dir / "best_model.pth")
    empty_data = tmp_path / "patches_kosong"
    (empty_data / "train").mkdir(parents=True)

    res = _run_script("--epochs", "1", "--checkpoint-dir", str(ckpt_dir),
                      "--data-dir", str(empty_data), "--allow-overwrite")
    assert res.returncode != 2
    assert "DIBATALKAN" not in res.stdout


# --------------------------------------------------------------------------- #
#  4b. Script Linux (PC server kampus)
# --------------------------------------------------------------------------- #
LINUX_DIR = os.path.join(PROJECT_ROOT, "scripts", "linux")


def test_script_linux_ada_dan_sintaks_bash_valid():
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash tidak tersedia di mesin ini")
    scripts = sorted(glob.glob(os.path.join(LINUX_DIR, "*.sh")))
    assert {"setup_env.sh", "check.sh", "train_main.sh", "train_compare.sh",
            "eval_final.sh", "gui.sh"}.issubset({os.path.basename(s) for s in scripts})
    for s in scripts:
        res = subprocess.run([bash, "-n", s], capture_output=True, text=True)
        assert res.returncode == 0, f"{s}: {res.stderr}"
        # LF saja (dibuat di Windows tapi dipakai di Linux)
        with open(s, "rb") as f:
            assert b"\r\n" not in f.read(), f"{s} masih CRLF"


def test_requirements_linux_konsisten_dengan_lock():
    lock = open(os.path.join(PROJECT_ROOT, "requirements.lock.txt"),
                encoding="utf-8").read().splitlines()
    lin = open(os.path.join(PROJECT_ROOT, "requirements-linux.txt"),
               encoding="utf-8").read().splitlines()
    lin_pkgs = [l for l in lin if l.strip() and not l.startswith("#")]
    assert any(l.startswith("pywin32") for l in lock)
    assert not any(l.lower().startswith(("pywin32", "pywinpty"))
                   for l in lin_pkgs), "paket khusus Windows masih ada di versi Linux"
    assert not any(l.startswith(("torch==", "torchvision==")) for l in lin_pkgs), \
        "torch harus dipasang dari index PyTorch, bukan dari requirements-linux.txt"
    assert any("numpy==" in l for l in lin_pkgs), "dependensi inti hilang"


# --------------------------------------------------------------------------- #
#  5. Regresi jalur vault: penulis note harus di dalam repo
# --------------------------------------------------------------------------- #
def test_penulis_vault_menunjuk_di_dalam_repo():
    """Catatan eksperimen harus ditulis DI DALAM repo, bukan di path absolut mesin penulis.

    Sebelumnya tes ini memaku path literal ".../TA/Anthel", sehingga selalu gagal
    pada salinan repo di mesin lain (mis. yang diperiksa pembimbing). Yang benar
    adalah memeriksa relasi: vault berada di dalam root repo, di bawah
    `Obsidian/08_Experiments`.
    """
    from src.data.preprocessing_logger import _project_root
    from src.utils.experiment_tracker import _obsidian_dir

    root = _project_root().resolve()
    vault = _obsidian_dir().resolve()

    assert root in vault.parents, f"vault {vault} di luar root repo {root}"
    assert vault.name == "08_Experiments", vault
    assert vault.parent.name == "Obsidian", vault
    # induk vault boleh belum ada (dibuat saat eksperimen pertama), root harus ada
    assert root.is_dir()