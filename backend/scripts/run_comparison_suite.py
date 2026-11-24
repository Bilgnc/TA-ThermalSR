"""Runner: latih + evaluasi model pembanding Bab IV secara berurutan.

Protokol IDENTIK dengan exp_001 (model utama):
  batch_size=4 · epochs=50 · lr=1e-4 · seed=42 · split train 2023 / val 2024
  early stopping patience=10, ReduceLROnPlateau factor 0.5 patience 5

Jalankan di background (Hermes terminal background=true + persist_on_release)
karena total ±7-8 jam di RTX 2060.

    python -u backend/scripts/run_comparison_suite.py
    python -u backend/scripts/run_comparison_suite.py --arches espcn --epochs 2   # uji
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def run(cmd: list[str], log_fh) -> int:
    log_fh.write(f"\n$ {' '.join(cmd)}\n")
    log_fh.flush()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    if p.stdout is not None:
        for line in p.stdout:
            log_fh.write(line)
            log_fh.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
    return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arches", nargs="*", default=["espcn", "vdsr", "edsr"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2,
                    help="Worker DataLoader (fallback otomatis ke 0 bila gagal)")
    ap.add_argument("--cache-ram", action="store_true",
                    help="Muat dataset ke RAM (butuh ~2,5 GB commit)")
    ap.add_argument("--no-pin-memory", action="store_true",
                    help="Lewatkan --no-pin-memory ke training (hemat commit Windows)")
    ap.add_argument("--no-fallback", action="store_true",
                    help="Jangan ulangi training dgn mode hemat memori saat gagal")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--amp", action="store_true",
                    help="Lewatkan --amp ke training (mixed precision fp16; "
                         "pakai setelan sama untuk semua model)")
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, "outputs", "logs"), exist_ok=True)
    log_path = os.path.join(ROOT, "outputs", "logs",
                            f"comparison_suite_{time.strftime('%Y%m%d_%H%M%S')}.log")

    t_start = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"SUITE START {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        lf.write(f"archs={args.arches} epochs={args.epochs} batch={args.batch_size}\n")

        results = {}
        for i, arch in enumerate(args.arches, 1):
            print(f"\n===== [{i}/{len(args.arches)}] {arch.upper()} =====", flush=True)
            lf.write(f"\n===== [{i}/{len(args.arches)}] {arch.upper()} =====\n")

            if not args.skip_train:
                cmd = [PY, "-u", os.path.join(HERE, "train_comparison_models.py"),
                       "--arch", arch, "--epochs", str(args.epochs),
                       "--batch-size", str(args.batch_size),
                       "--num-workers", str(args.num_workers)]
                if args.cache_ram:
                    cmd.append("--cache-ram")
                if args.no_pin_memory:
                    cmd.append("--no-pin-memory")
                if args.amp:
                    cmd.append("--amp")
                rc = run(cmd, lf)
                if rc != 0 and not args.no_fallback:
                    # Fallback hemat memori: tanpa worker & tanpa pin_memory
                    # (gejala: RuntimeError shared file mapping error 1455 /
                    # OpenBLAS allocation failed = commit memori Windows habis).
                    print(f"TRAIN {arch} gagal (exit {rc}) — ulang dgn mode hemat memori "
                          f"(workers=0, no-pin-memory)", flush=True)
                    lf.write(f"\n[fallback] {arch}: workers=0 pin_memory=off\n")
                    base = [c for c in cmd
                            if c not in ("--cache-ram", "--no-pin-memory")]
                    base = base[:-2] + ["--num-workers", "0"]      # buang nilai workers
                    cmd2 = base + ["--no-pin-memory"]
                    rc = run(cmd2, lf)
                if rc != 0:
                    print(f"TRAIN {arch} GAGAL TOTAL (exit {rc}) — lanjut arsitektur berikutnya",
                          flush=True)
                    results[arch] = f"train_failed({rc})"
                    continue

            if not args.skip_eval:
                rc = run([PY, "-u", os.path.join(HERE, "evaluate_arch.py"),
                          "--arch", arch], lf)
                results[arch] = "ok" if rc == 0 else f"eval_failed({rc})"

            print(f"PROGRESS {i}/{len(args.arches)} selesai: {arch} "
                  f"({(time.time()-t_start)/3600:.2f} jam total)", flush=True)

        lf.write("\nSUITE SUMMARY\n")
        for k, v in results.items():
            lf.write(f"  {k}: {v}\n")
        lf.write(f"TOTAL {(time.time()-t_start)/3600:.2f} jam\n")

    print(f"\nSUITE DONE {time.strftime('%H:%M:%S')} | "
          f"total {(time.time()-t_start)/3600:.2f} jam | log: {log_path}", flush=True)
    print(f"ringkasan: {results}", flush=True)


if __name__ == "__main__":
    main()