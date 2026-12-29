#!/bin/bash
#SBATCH --job-name=swa-planes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=104G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=00:30:00
#SBATCH --output=train-%A-%a.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
mode=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" modes.txt)
[[ "$mode" =~ ^i(7|5678)_d[0-9]+$ ]]
out="runs/$mode/$SLURM_JOB_ID"
n=$SLURM_GPUS_ON_NODE
test "$n" -eq 4
echo "start $mode GPUs=$n job=$SLURM_JOB_ID time=$(date) host=$(hostname)"
sha256sum -c training.sha256
if test -s "metrics/$mode.json";then echo "Already evaluated $mode";exit 0;fi
srun torchrun --standalone --nproc-per-node="$n" train/train_01b_optimized.py --rope "$mode" --seed 42 --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
echo "completed training $(date)"
extra=()
if [[ "$mode" == i7_d128 ]];then
  extra+=(--checkpoint "$HOME/checkpoints/assignment-3/rope_01b/trajectory-47172/rope_0.1b_partial_seed42_3815steps_47172.pt")
  extra+=(--checkpoint "$HOME/checkpoints/assignment-3/baseline_0.1b_final.pt")
  extra+=(--checkpoint "$HOME/projects/assignment-3/swa16_20261227_01a2b6a6/runs/swa16_nope/184898/final.pt")
fi
srun torchrun --standalone --nproc-per-node="$n" train/compare_val.py --out metrics --checkpoint "$out/final.pt" "${extra[@]}"
test -s "metrics/$mode.json"
echo "done $(date)"
