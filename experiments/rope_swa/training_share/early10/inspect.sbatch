#!/bin/bash
#SBATCH --job-name=early-progress
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:05:00
#SBATCH --output=progress-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OPENBLAS_NUM_THREADS=1
python -Bu inspect_partial.py "$1"
