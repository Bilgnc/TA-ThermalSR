# Script Linux (PC server kampus)

> **Angka resmi (2026-10-29):** PSNR 59,77 dB vs bicubic 57,78 dB (+1,99),
> 26.335 patch, protokol **bicubic 4×**. Dokumen ini mungkin masih memuat angka
> protokol lama (57,04 dB) sebagai catatan sejarah — lihat `docs/ANGKA_RESMI.md`.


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
