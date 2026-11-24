"""Jejak asal-usul (provenance) untuk berkas metrik resmi.

Kenapa ada: `results/metrics/final_results_val_full.json` adalah sumber angka Bab IV,
tetapi JSON-nya tidak menyimpan seed, hash konfigurasi, commit kode, atau sidik jari
dataset. Tanpa itu, dua angka yang mirip tidak bisa dibedakan: hasil kode ini, hasil
versi lama, atau hasil yang datasetnya berbeda.

Aturan desain:
- JSON metrik TIDAK diubah (sha256-nya harus tetap sama seperti yang dilaporkan).
- Semua jejak ditulis ke sidecar `<nama>.meta.json` di sebelah berkas metrik.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Mapping, Optional

BLOK_HASH = 1 << 20


def sha256_file(path: str) -> str:
    """SHA-256 isi berkas (dibaca per 1 MB, aman untuk berkas besar)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blok = f.read(BLOK_HASH)
            if not blok:
                break
            h.update(blok)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """SHA-256 dari JSON yang dinormalkan (kunci terurut, tanpa spasi)."""
    teks = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(teks.encode("utf-8")).hexdigest()


def git_info(root: Optional[str] = None) -> Dict[str, Any]:
    """Commit/branch/status kotor repo. Gagal -> dict dengan nilai None."""
    cwd = root or os.getcwd()

    def _git(*args: str) -> Optional[str]:
        try:
            hasil = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                                   text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return hasil.stdout.strip() if hasil.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": None if status is None else bool(status.strip()),
        "dirty_files": None if not status else len(status.splitlines()),
    }


def runtime_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:                                     # torch opsional; jangan wajib
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_mb"] = int(torch.cuda.get_device_properties(0).total_memory / 2**20)
    except Exception:
        info["torch"] = None
    return info


def dataset_fingerprint(folder: str) -> Dict[str, Any]:
    """Sidik jari isi folder patch: jumlah berkas, total byte, hash daftar nama+ukuran.

    Memakai nama + ukuran (bukan isi setiap .npy) supaya cepat; perubahan isi
    tanpa perubahan nama/ukuran tidak tertangkap — karena itu hash berkas
    individual tetap dicatat untuk `hr`/`lr` sebagai sampel terkontrol.
    """
    out: Dict[str, Any] = {"folder": os.path.abspath(folder), "ada": os.path.isdir(folder)}
    if not out["ada"]:
        return out
    entri = []
    total = 0
    for akar, _, berkas in os.walk(folder):
        for nama in sorted(berkas):
            if not nama.endswith(".npy"):
                continue
            p = os.path.join(akar, nama)
            ukuran = os.path.getsize(p)
            total += ukuran
            rel = os.path.relpath(p, folder).replace("\\", "/")
            entri.append(f"{rel}:{ukuran}")
    entri.sort()
    out.update({
        "n_files": len(entri),
        "total_bytes": total,
        "hash_daftar": hashlib.sha256("\n".join(entri).encode("utf-8")).hexdigest(),
    })
    return out


def hash_configs(paths: Iterable[str]) -> Dict[str, Any]:
    """Hash tiap berkas konfigurasi; kunci = nama berkas (konsisten ada/tidak ada)."""
    hasil: Dict[str, Any] = {}
    for p in paths:
        nama = os.path.basename(str(p)) if p else "(kosong)"
        kunci = nama
        if kunci in hasil:                   # nama sama dari folder berbeda
            kunci = f"{nama}::{os.path.abspath(str(p))}"
        hasil[kunci] = {
            "path": os.path.abspath(str(p)) if p else None,
            "ada": bool(p) and os.path.isfile(str(p)),
            "sha256": sha256_file(p) if p and os.path.isfile(str(p)) else None,
        }
    return hasil


def build_meta(*, config_paths: Iterable[str] = (), dataset_dir: Optional[str] = None,
               seed: Optional[int] = None, argv: Optional[Iterable[str]] = None,
               extra: Optional[Mapping[str, Any]] = None,
               repo_root: Optional[str] = None) -> Dict[str, Any]:
    """Rakit metadata provenance (semua serializable JSON)."""
    meta: Dict[str, Any] = {
        "dibuat_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "argv": list(argv) if argv is not None else list(sys.argv),
        "repo": git_info(repo_root),
        "runtime": runtime_info(),
        "config": hash_configs(config_paths),
    }
    if dataset_dir:
        meta["dataset"] = dataset_fingerprint(dataset_dir)
    if extra:
        meta["extra"] = dict(extra)
    return meta


def sidecar_path(metrics_path: str) -> str:
    """`x/final_results_val_full.json` -> `x/final_results_val_full.meta.json`."""
    akar, ekst = os.path.splitext(metrics_path)
    return f"{akar}.meta{ekst or '.json'}"


def write_sidecar(metrics_path: str, meta: Mapping[str, Any]) -> str:
    """Tulis sidecar + cap sha256 berkas metriknya sendiri."""
    isi = dict(meta)
    isi["metrics_file"] = os.path.abspath(metrics_path)
    isi["metrics_sha256"] = (sha256_file(metrics_path)
                             if os.path.isfile(metrics_path) else None)
    isi["meta_sha256"] = sha256_json({k: v for k, v in isi.items() if k != "meta_sha256"})
    tujuan = sidecar_path(metrics_path)
    with open(tujuan, "w", encoding="utf-8") as f:
        json.dump(isi, f, indent=2, sort_keys=True)
    return tujuan


def read_sidecar(metrics_path: str) -> Dict[str, Any]:
    with open(sidecar_path(metrics_path), "r", encoding="utf-8") as f:
        return json.load(f)


def verify_sidecar(metrics_path: str) -> Dict[str, Any]:
    """Periksa apakah berkas metrik masih sama dengan yang dicatat di sidecar."""
    meta = read_sidecar(metrics_path)
    sekarang = sha256_file(metrics_path) if os.path.isfile(metrics_path) else None
    return {"cocok": sekarang == meta.get("metrics_sha256"),
            "sekarang": sekarang,
            "tercatat": meta.get("metrics_sha256"),
            "meta": meta}