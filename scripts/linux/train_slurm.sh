#!/usr/bin/env bash
#SBATCH --job-name=thermal-sr
#SBATCH --output=outputs/logs/slurm_%j.log
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#
# Template SLURM (HANYA bila PC kampus berupa cluster, bukan workstation biasa).
# Cek dulu:  sinfo  |  squeue  |  scontrol show config | grep -i gres
# Kirim job:  sbatch scripts/linux/train_slurm.sh
#
# Sesuaikan nama partisi/GRES dengan aturan kampus (mis. --partition=gpu,
# --gres=gpu:rtx2080:1, atau --constraint=...). Tanya admin bila ragu.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "venv belum ada — jalankan setup_env.sh di node login"; exit 1; }

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p outputs/logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="outputs/logs/train_main_slurm_${STAMP}.log"

echo "Node: $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

"$PY" -u backend/scripts/train_exp_001.py \
  --amp --num-workers "${SLURM_CPUS_PER_TASK:-8}" --metric-subset 2000 \
  2>&1 | tee "$LOG"
