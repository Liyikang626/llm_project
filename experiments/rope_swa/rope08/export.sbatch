#!/bin/bash
#SBATCH --job-name=task4-tables
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --output=tables-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bu export.py
