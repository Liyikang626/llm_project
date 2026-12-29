#!/bin/bash
#SBATCH -p gpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=00:35:00
#SBATCH --job-name=rope-stats
#SBATCH --output=collect-%j.log
set -eo pipefail
umask 077
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=12 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
grep -m1 'model name' /proc/cpuinfo
python src/collect.py "$@"
