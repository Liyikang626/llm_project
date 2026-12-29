#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=18G
#SBATCH --time=00:14:00
#SBATCH --job-name=swa16-probe
#SBATCH --output=probe-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mode=$1
if [[ $mode == baseline ]]; then
    ref=~/checkpoints/assignment-3/baseline_0.1b_final.pt
elif [[ $mode == partial ]]; then
    ref=~/checkpoints/assignment-3/rope_01b/rope_0.1b_partial_seed42_3815steps_34639.pt
    python check_model.py
else
    ref="runs/$mode/$2/final.pt"
fi
test -s "$ref"
python probe.py --checkpoint "$ref" --mode "$mode"
