#!/bin/bash
#SBATCH --job-name=drop78
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=00:36:00
#SBATCH --output=train-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
sha256sum -c training.sha256
test "$SLURM_GPUS_ON_NODE" -eq 4
python -Bu check_tables.py
python -Bu verify_cuda.py
out="runs/drop78/$SLURM_JOB_ID"
test ! -e "$out"
srun torchrun --standalone --nproc-per-node=4 train/train_01b_optimized.py --rope drop78 --seed 42 --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
refs=(--checkpoint "$HOME/checkpoints/assignment-3/baseline_0.1b_final.pt" --checkpoint "$HOME/checkpoints/assignment-3/rope_01b/trajectory-47172/rope_0.1b_partial_seed42_3815steps_47172.pt")
srun torchrun --standalone --nproc-per-node=4 train/compare_val.py --out metrics --checkpoint "$out/final.pt" "${refs[@]}"
srun torchrun --standalone --nproc-per-node=4 train/compare_val.py --out metrics --disable78 "${refs[@]}"
