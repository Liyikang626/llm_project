#!/bin/bash
#SBATCH --job-name=rope-report
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:06:00
#SBATCH --output=report-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-$SLURM_JOB_ID" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c analysis.sha256 --quiet
python -Bu aggregate.py --stage "$1"
