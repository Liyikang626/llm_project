#!/bin/bash
#SBATCH --job-name=rope08-yarn-ruler
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-rope08-yarn-%j.log
set -euo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source /etc/llm-cluster/proxy-direct.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$RULER_DEPS:${PYTHONPATH:-}"
sha256sum -c evaluation.sha256
out="results/$SLURM_JOB_ID"
export LAUNCH_COMMAND="srun python -B yarn_worker.py --samples results/194387 --ruler $RULER_DIR --output $out"
srun python -B check.py --cuda
srun python -B yarn_check.py
srun python -B yarn_worker.py --samples results/194387 --ruler "$RULER_DIR" --output "$out"
