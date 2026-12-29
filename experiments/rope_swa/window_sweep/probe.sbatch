#!/bin/bash
#SBATCH --job-name=swa-probe
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:24:00
#SBATCH --output=probe-%A-%a.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c probe.sha256
widths=(128 256 384 768 1024 1536 2048 512)
python -Bu probe.py "${widths[$SLURM_ARRAY_TASK_ID]}"
