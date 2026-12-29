#!/bin/bash
#SBATCH --job-name=rope-bias
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=01:00:00
#SBATCH --output=train-%A-%a.log
#SBATCH --array=0-6%2
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
modes=(G H D E F A B)
mode=${1:-${modes[$SLURM_ARRAY_TASK_ID]}}
seed=${2:-42}
[[ $mode =~ ^[A-H]$ && $seed =~ ^[0-9]+$ ]]
test "$SLURM_GPUS_ON_NODE" -eq 4
out="runs/$mode/s$seed/$SLURM_JOB_ID"
test ! -e "$out"
echo "START mode=$mode seed=$seed job=$SLURM_JOB_ID GPUs=$SLURM_GPUS_ON_NODE $(date)"
sha256sum -c training.sha256
srun torchrun --standalone --nproc-per-node=4 train/train_01b_optimized.py --rope "$mode" --seed "$seed" --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
srun torchrun --standalone --nproc-per-node=4 train/compare_val.py --rope "$mode" --out "metrics/$mode/s$seed" --checkpoint "$out/final.pt"
echo "DONE $mode $seed $(date)"
