#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=00:32:00
#SBATCH --time-min=00:24:00
#SBATCH --output=slurm-%j.log
#SBATCH --kill-on-invalid-dep=yes
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
arm=${1:?Specify arm A, B, C, D or E}
[[ "$arm" =~ ^[ABCDE]$ ]] && [[ "$SLURM_GPUS_ON_NODE" = 4 ]] || exit 2
sha256sum --check --quiet sources.sha256
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
extra=()
if [[ "$arm" = E ]]; then
  target=$(python -c 'import json; x=json.load(open("runs/C/complete.json")); assert x["arm"]=="C" and x["steps"]==3815 and x["full_data_verified"] and x["job"]==open("tracking/C/job").read().strip(); print(x["pre_cooldown_lr"])')
  extra=(--target "$target")
fi
srun torchrun --standalone --nproc_per_node=4 train.py --arm "$arm" \
    --initial "${INITIAL:?}" --data-root "${DATA_ROOT:?}" --output-dir "runs/$arm" "${extra[@]}"
