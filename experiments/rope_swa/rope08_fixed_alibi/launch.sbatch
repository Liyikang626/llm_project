#!/bin/bash
#SBATCH --job-name=rope08-original-alibi
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --gres=gpu:8
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-rope08-original-alibi-%j.log
set -euo pipefail
cd /home/15Cu2Plus/llm_project_rope_swa/experiments/rope_swa/rope08_fixed_alibi
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source /etc/llm-cluster/proxy-direct.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS=1
sha256sum -c training.sha256
out="runs/fixed_alibi/s42/$SLURM_JOB_ID"
test ! -e "$out"
mkdir -p "$out"
export LAUNCH_COMMAND="srun torchrun --standalone --nproc-per-node=8 train/train.py --rope fixed_alibi --seed 42 --steps 15260 --output-dir $out"
# Numerical GPU checks precede the full run within this single allocation.
srun python -B check_cuda.py
timeout 600s srun torchrun --standalone --nproc-per-node=8 train/train.py --rope fixed_alibi --seed 42 --steps 15260 --smoke-steps 3 --output-dir "$out/smoke"
srun torchrun --standalone --nproc-per-node=8 train/train.py --rope fixed_alibi --seed 42 --steps 15260 --output-dir "$out"
test -s "$out/final.pt"
