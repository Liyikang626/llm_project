#!/bin/bash
#SBATCH --job-name=pLoss08
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:13:00
#SBATCH --array=0-2
#SBATCH --output=phase_loss-%A-%a.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c phase_loss.sha256
python -Bu phase_loss.py "$SLURM_ARRAY_TASK_ID" 3
