#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --job-name=bias-EDC
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=probe-%A-%a.log
#SBATCH --array=0-2
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c code.sha256
modes=(E D C)
python -Bu probe.py "${modes[$SLURM_ARRAY_TASK_ID]}"
