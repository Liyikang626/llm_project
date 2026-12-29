#!/bin/bash
#SBATCH --job-name=attn08sum
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:06:00
#SBATCH --output=combine-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Bu combine.py
