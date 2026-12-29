#!/bin/bash
#SBATCH --job-name=swa-val-test
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:06:00
#SBATCH --output=cuda-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -Bu gpu_probe.py test
