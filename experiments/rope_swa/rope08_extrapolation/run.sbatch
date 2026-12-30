#!/bin/bash
#SBATCH --job-name=rope08-long-context
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-rope08-long-%j.log
set -euo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source /etc/llm-cluster/proxy-direct.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
test -n "${RULER_DIR:?supply pinned official RULER checkout}"
test -n "${ROPE08_CODE:?supply b66884e optimized module directory}"
test -n "${RULER_DEPS:?supply isolated RULER generation dependencies}"
export PYTHONPATH="$RULER_DEPS:${PYTHONPATH:-}"
out="results/$SLURM_JOB_ID"
mkdir -p "$out"
sha256sum -c evaluation.sha256
export LAUNCH_COMMAND="srun python -B worker.py --ruler $RULER_DIR --output $out"
srun python -B check.py --cuda
srun python -B prepare.py --ruler "$RULER_DIR" --output "$out"
srun python -B worker.py --ruler "$RULER_DIR" --output "$out"
