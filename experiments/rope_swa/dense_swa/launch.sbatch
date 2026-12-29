#!/bin/bash
#SBATCH --job-name=swa-dense
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=00:36:00
#SBATCH --array=0-3
#SBATCH --output=dense-%A-%a.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
sha256sum -c training.sha256
test "$SLURM_GPUS_ON_NODE" -eq 4
modes=(d480 d512 d544 r512)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
out="runs/$mode/$SLURM_JOB_ID"
test ! -e "$out"
python -Bu check_tables.py "$mode"
python -Bu verify_cuda.py "$mode"
srun torchrun --standalone --nproc-per-node=4 train/train_01b_optimized.py --rope "$mode" --seed 42 --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
srun torchrun --standalone --nproc-per-node=4 train/compare_val.py --out metrics --checkpoint "$out/final.pt"
