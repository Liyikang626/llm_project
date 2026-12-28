#!/bin/bash
#SBATCH --job-name=kd-body-100
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:48:00
#SBATCH --output=slurm-%A_%a.out
set -eo pipefail
umask 077
source /etc/profile.d/llm-conda.sh
conda activate llmenv
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_CACHE_DIR="$HOME/.cache/triton-kdbody"
command -v zstd >/dev/null
echo "array=$SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID node=$(hostname) commit=$(git rev-parse HEAD)"
git diff --quiet HEAD -- distill/body100
srun python -Bu distill/body100/train.py "$1" "$SLURM_ARRAY_TASK_ID"
