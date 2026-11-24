"""Pre-flight check sebelum training/evaluasi — terutama di PC server kampus.

Memeriksa environment, data, checkpoint, dan config, lalu memberi putusan
READY / READY WITH WARNINGS / NOT READY. Tidak mengubah apa pun.

Usage:
    .venv/Scripts/python.exe backend/scripts/check_env.py
    .venv/Scripts/python.exe backend/scripts/check_env.py --json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

OK, WARN, BAD = "[ OK ]", "[WARN]", "[FAIL]"


def _torch_info() -> dict:
    try:
        import torch
    except ImportError as exc:            # pragma: no cover
        return {"error": str(exc)}
    info = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "devices": [],
    }
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({
                "name": p.name,
                "vram_gb": round(p.total_memory / 1e9, 1),
                "capability": f"{p.major}.{p.minor}",
            })
    return info


def _mem_disk() -> dict:
    out = {}
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        out["ram_total_gb"] = round(st.ullTotalPhys / 2 ** 30, 1)
        out["ram_avail_gb"] = round(st.ullAvailPhys / 2 ** 30, 1)
        out["commit_total_gb"] = round(st.ullTotalPageFile / 2 ** 30, 1)
        out["commit_avail_gb"] = round(st.ullAvailPageFile / 2 ** 30, 1)
    except Exception:
        pass
    if "ram_total_gb" not in out:
        # Linux/Unix: /proc/meminfo (MemAvailable sudah memperhitungkan cache)
        try:
            mem = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    mem[k.strip()] = float(v.strip().split()[0])  # kB
            out["ram_total_gb"] = round(mem.get("MemTotal", 0) / 2 ** 20, 1)
            out["ram_avail_gb"] = round(
                mem.get("MemAvailable", mem.get("MemFree", 0)) / 2 ** 20, 1)
        except Exception:
            pass
    try:
        du = shutil.disk_usage(str(PROJECT_ROOT))
        out["disk_free_gb"] = round(du.free / 2 ** 30, 1)
    except Exception:
        pass
    # Info driver NVIDIA (Linux: nvidia-smi ada; Windows: sering ada juga)
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            out["nvidia_smi"] = res.stdout.strip().splitlines()
    except Exception:
        pass
    return out


def _dataset_report() -> dict:
    base = PROJECT_ROOT / "dataset" / "processed" / "patches"
    rep = {"root": str(base), "splits": {}}
    for split in ("train", "val", "test"):
        hr = base / split / "hr"
        rep["splits"][split] = {
            "exists": hr.is_dir(),
            "hr": len(list(hr.glob("*.npy"))) if hr.is_dir() else 0,
            "lr": len(list((base / split / "lr").glob("*.npy"))),
            "mask": len(list((base / split / "mask").glob("*.npy"))),
        }
    raw = PROJECT_ROOT / "dataset" / "raw" / "landsat_java"
    rep["raw_landsat"] = len(list(raw.glob("*.tif")))
    rep["raw_landsat_mb"] = round(
        sum(f.stat().st_size for f in raw.glob("*.tif")) / 2 ** 20, 1)
    rep["raw_era5"] = len(list((PROJECT_ROOT / "dataset" / "raw").rglob("*.nc")))
    return rep


def _config_report(config_path: Path) -> dict:
    try:
        import yaml
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        return {"error": str(exc)}
    t = cfg.get("training", {})
    cm = cfg.get("cloud_mask", {})
    return {
        "path": str(config_path),
        "epochs": t.get("epochs"),
        "batch_size": t.get("batch_size"),
        "learning_rate": t.get("learning_rate"),
        "checkpoint_dir": t.get("checkpoint_dir"),
        "cloud_mask_enabled": cm.get("enabled"),
        "minimum_valid_fraction_per_patch": cm.get("minimum_valid_fraction_per_patch"),
    }


def _checkpoint_report() -> dict:
    ck = PROJECT_ROOT / "outputs" / "checkpoints"
    rep = {"dir": str(ck), "main": {}, "comparison": {}}
    best = ck / "best_model.pth"
    if best.is_file():
        try:
            import torch
            d = torch.load(str(best), map_location="cpu", weights_only=False)
            rep["main"] = {"file": best.name, "epoch": d.get("epoch"),
                           "meta": d.get("_meta")}
        except Exception as exc:
            rep["main"] = {"file": best.name, "error": str(exc)}
    else:
        rep["main"] = {"error": "best_model.pth tidak ada"}
    for arch in ("residual", "espcn", "edsr", "vdsr"):
        p = ck / f"cmp_{arch}" / "best_model.pth"
        if p.is_file():
            try:
                import torch
                d = torch.load(str(p), map_location="cpu", weights_only=False)
                rep["comparison"][arch] = {"epoch": d.get("epoch"),
                                           "meta": d.get("_meta")}
            except Exception as exc:
                rep["comparison"][arch] = {"error": str(exc)}
    hist = ck / "training_history.json"
    if hist.is_file():
        try:
            with open(hist, encoding="utf-8") as f:
                h = json.load(f)
            vals = h.get("val_loss") or []
            rep["main"]["history_epochs"] = len(h.get("epoch") or [])
            rep["main"]["history_best_val_loss"] = float(min(vals)) if vals else None
        except Exception:
            pass
    return rep


def _metrics_report() -> dict:
    m = PROJECT_ROOT / "results" / "metrics"
    out = {}
    for name in ("final_results_val_full.json", "final_results_espcn_val_full.json",
                 "final_results_edsr_val_full.json"):
        p = m / name
        out[name] = bool(p.is_file())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-flight check environment & data")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "exp_001.yaml"))
    ap.add_argument("--json", action="store_true", help="Cetak JSON saja")
    args = ap.parse_args()

    warnings: list[str] = []
    failures: list[str] = []

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "project_root": str(PROJECT_ROOT),
        "torch": _torch_info(),
        "system": _mem_disk(),
        "dataset": _dataset_report(),
        "config": _config_report(Path(args.config)),
        "checkpoints": _checkpoint_report(),
        "metrics": _metrics_report(),
    }

    print("=" * 72)
    print("PRE-FLIGHT CHECK — Thermal Image Super Resolution")
    print("=" * 72)
    print(f"Python      : {report['python']}  ({platform.system()} {platform.release()})")
    print(f"Proyek      : {PROJECT_ROOT}")

    t = report["torch"]
    if "error" in t:
        failures.append(f"PyTorch tidak bisa diimpor: {t['error']}")
        print(f"{BAD} PyTorch tidak bisa diimpor: {t['error']}")
    else:
        print(f"PyTorch     : {t['torch']} (cuda build {t['cuda_version']})")
        if t["cuda_available"]:
            for d in t["devices"]:
                print(f"{OK} GPU: {d['name']} — VRAM {d['vram_gb']} GB "
                      f"(compute {d['capability']})")
        else:
            warnings.append("CUDA tidak tersedia → training akan jalan di CPU "
                            "(lambat). Periksa driver/torch build di server.")
            print(f"{WARN} CUDA tidak tersedia — training akan sangat lambat di CPU")

    s = report["system"]
    for line in s.get("nvidia_smi", []) or []:
        print(f"Driver GPU  : {line}")
    print(f"RAM         : {s.get('ram_avail_gb')} GB tersedia dari "
          f"{s.get('ram_total_gb')} GB")
    if "commit_avail_gb" in s:
        print(f"Commit mem  : {s['commit_avail_gb']} GB tersedia dari "
              f"{s['commit_total_gb']} GB")
        if s["commit_avail_gb"] < 3:
            warnings.append(
                f"Sisa commit memori {s['commit_avail_gb']} GB (< 3 GB): pakai "
                "num_workers=0/2 + --no-pin-memory agar tidak kena error "
                "'shared file mapping 1455'.")
            print(f"{WARN} Sisa commit memori sempit → pakai --no-pin-memory")
    print(f"Disk bebas  : {s.get('disk_free_gb')} GB")

    print("-" * 72)
    ds = report["dataset"]
    for split, info in ds["splits"].items():
        if not info["exists"]:
            print(f"{WARN} patch split '{split}' tidak ada")
            continue
        tag = OK if info["hr"] else WARN
        print(f"{tag} patch {split}: hr={info['hr']} lr={info['lr']} mask={info['mask']}")
        if info["hr"] and info["mask"] == 0:
            warnings.append(
                f"split '{split}' belum punya mask QA_PIXEL → loss/metrik berjalan "
                "tanpa mask (piksel awan belum dikecualikan). Jalankan "
                "preprocess_java_patches.py dengan data ber-QA_PIXEL.")
    print(f"{OK if ds['raw_landsat'] else BAD} scene mentah Landsat: "
          f"{ds['raw_landsat']} berkas ({ds['raw_landsat_mb']} MB) | ERA5: {ds['raw_era5']}")
    if not ds["raw_landsat"]:
        failures.append("Tidak ada scene mentah Landsat — dataset belum disalin.")

    print("-" * 72)
    cfg = report["config"]
    if "error" in cfg:
        failures.append(f"Config tidak terbaca: {cfg['error']}")
        print(f"{BAD} config: {cfg['error']}")
    else:
        print(f"{OK} config {Path(cfg['path']).name}: epochs={cfg['epochs']} "
              f"batch={cfg['batch_size']} lr={cfg['learning_rate']}")
        print(f"     cloud_mask.enabled={cfg['cloud_mask_enabled']} "
              f"min_valid_frac={cfg['minimum_valid_fraction_per_patch']}")
        if not cfg["cloud_mask_enabled"]:
            warnings.append("cloud_mask.enabled=false → piksel awan diperlakukan "
                            "sebagai suhu valid.")

    print("-" * 72)
    ck = report["checkpoints"]
    main_ck = ck["main"]
    if "error" in main_ck:
        warnings.append(f"Checkpoint utama: {main_ck['error']}")
        print(f"{WARN} checkpoint utama: {main_ck['error']}")
    else:
        print(f"{OK} checkpoint utama: epoch {main_ck.get('epoch')} "
              f"(history {main_ck.get('history_epochs')} epoch, "
              f"best val_loss {main_ck.get('history_best_val_loss')})")
        if len(ck["comparison"]) < 3:
            print(f"{WARN} checkpoint pembanding: hanya "
                  f"{sorted(ck['comparison'])} — EDSR/ESPCN/VDSR belum lengkap di mesin ini")
    for arch, info in ck["comparison"].items():
        print(f"     cmp_{arch}: epoch {info.get('epoch')}")

    print("-" * 72)
    print("Metrik resmi:", ", ".join(f"{k}={'ada' if v else 'tidak ada'}"
                                     for k, v in report["metrics"].items()))

    print("=" * 72)
    if failures:
        print("PUTUSAN: NOT READY")
        for f in failures:
            print(f"  {BAD} {f}")
    elif warnings:
        print("PUTUSAN: READY WITH WARNINGS")
        for w in warnings:
            print(f"  {WARN} {w}")
    else:
        print("PUTUSAN: READY")
    print("=" * 72)

    report["verdict"] = ("NOT_READY" if failures
                         else ("READY_WITH_WARNINGS" if warnings else "READY"))
    report["warnings"] = warnings
    report["failures"] = failures
    out_path = PROJECT_ROOT / "outputs" / "check_env_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Laporan JSON: {out_path}")
    if args.json:
        # JSON lengkap (termasuk verdict/warnings) juga dicetak ke stdout.
        print(json.dumps(report, indent=2, default=str))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())