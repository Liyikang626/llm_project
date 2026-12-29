#!/bin/bash
#SBATCH --job-name=dense-probe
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
modes=(d480 d512 d544 r512)
python -Bu probe.py "${modes[$SLURM_ARRAY_TASK_ID]}"
