#!/bin/bash
#SBATCH --job-name=swa-prefix
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=204G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=00:14:00
#SBATCH --array=42-45%1
#SBATCH --output=prefix-%A-%a.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export SWANLAB_MODE=offline OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python -Bu run_prefix.py
