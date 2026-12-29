#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=00:38:00
#SBATCH --output=train-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
mode=$1
[[ $mode == swa16_nope || $mode == swa16_alibi ]]
out=runs/$mode/$SLURM_JOB_ID
n=$SLURM_GPUS_ON_NODE
echo "start $mode GPUs=$n job=$SLURM_JOB_ID time=$(date)"
sha256sum -c training.sha256
srun torchrun --standalone --nproc-per-node="$n" train/train_01b_optimized.py --rope "$mode" --seed 42 --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
echo "completed training $(date)"
# Optional common validation pass after training. Use a separate process for clean model loading.
if [[ -e train/compare_val.py ]]; then
  extra=()
  if [[ "$mode" == swa16_nope ]]; then extra+=(--baselines); fi
  srun torchrun --standalone --nproc-per-node="$n" train/compare_val.py --out metrics --checkpoint "$out/final.pt" "${extra[@]}"
fi
echo "done $(date)"
