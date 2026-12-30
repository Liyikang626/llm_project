#!/bin/bash
#SBATCH --job-name=01b-global-half
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source /etc/llm-cluster/proxy-direct.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
sha256sum -c training.sha256
export EXPERIMENT_COMMIT=$(git rev-parse HEAD)
test "$EXPERIMENT_COMMIT" = "$(cat submitted_commit.txt)"
modes=(fixed learned)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
export LAUNCH_COMMAND="torchrun --standalone --nproc-per-node=4 train/train_01b_optimized.py --rope $mode --seed 42 --steps 3815"
out="runs/$mode/seed42/$SLURM_ARRAY_JOB_ID"
test ! -e "$out"
echo "START commit=$EXPERIMENT_COMMIT mode=$mode job=$SLURM_JOB_ID $(date -Is)"
srun torchrun --standalone --nproc-per-node=4 train/train_01b_optimized.py --rope "$mode" --seed 42 --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
echo "DONE $mode $(date -Is)"
