#!/bin/bash
#SBATCH --job-name=rope-bias-test
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:06:00
#SBATCH --output=smoke-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
sha256sum -c training.sha256 --quiet
python -Bu check_cuda.py
torchrun --standalone --nproc-per-node=1 train/train_01b_optimized.py --rope H --seed 42 --steps 3815 --smoke-steps 3 --output-dir "smoke/$SLURM_JOB_ID"
