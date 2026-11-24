# Script Linux (PC server kampus)

> **DOKUMEN HISTORIS — pra-dataset EE.**
> Angka yang berlaku sekarang: **PSNR 55,579 dB vs bicubic 54,067 dB (+1,513)**
> pada 904 patch uji, dataset EE (exp_004) — lihat `docs/ANGKA_RESMI.md`.
> Angka 59,77 / 57,78 dB di dokumen ini berasal dari protokol 2026-10-29 dan hanya
> berlaku sebagai catatan sejarah, bukan hasil yang dilaporkan.


| Script | Fungsi |
|---|---|
| `setup_env.sh` | buat `.venv`, pasang PyTorch CUDA + `requirements-linux.txt`, verifikasi |
| `check.sh` | pre-flight `check_env.py` (putusan READY / WARNINGS / NOT READY) |
| `train_main.sh` | training model utama (exp_001), log bertimestamp |
| `train_compare.sh` | training model pembanding (ESPCN/EDSR/VDSR) |
| `eval_final.sh` | evaluasi val penuh 26.256 patch (angka resmi Bab IV) |
| `gui.sh` | GUI Streamlit headless + petunjuk SSH tunnel |
| `train_slurm.sh` | template `sbatch` (hanya bila kampus memakai SLURM) |

Variabel lingkungan yang didukung: `CUDA_TAG`, `WORKERS`, `EPOCHS`,
`METRIC_SUBSET`, `AMP_FLAG`, `SMOKE`, `PORT`.

Contoh urutan aman:

```bash
bash scripts/linux/setup_env.sh
bash scripts/linux/check.sh
SMOKE=1 EPOCHS=2 bash scripts/linux/train_main.sh     # uji cepat, folder _smoke
bash scripts/linux/train_main.sh                      # 50 epoch penuh
bash scripts/linux/eval_final.sh
```

Panduan lengkap: `docs/server_handoff_linux.md`
