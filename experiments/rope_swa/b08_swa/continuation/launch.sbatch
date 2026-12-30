#!/bin/bash
#SBATCH --job-name=B08-swa8-fast
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:h100:8
#SBATCH --time=12:00:00
#SBATCH --output=train-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONUNBUFFERED=1
export TASK4_TILE_KERNELS=1 TASK4_DEEP_GEMM=1 TASK4_FUSED_QK_ROPE=1 TASK4_FUSED_GATE_EPILOGUE=1 TASK4_FUSED_GATE_FORWARD=1
test "$SLURM_GPUS_ON_NODE" -eq 8
echo "B08 start job=$SLURM_JOB_ID $(date -Is)"
sha256sum -c training.sha256 --quiet
test ! -e run/final.pt
test -s run/resume/latest.json
test -s run/recovery-check.json
test -s run/train.jsonl
python -B check_data.py --reference reference_08b.json
python -B check_loader.py --src train --reference loader_08b.json
python -Bu check.py
python -Bu check_cuda.py
# Reserve 20 min for a safe checkpoint and scheduling. SLURM_JOB_END_TIME is in epoch seconds.
export B08_STOP_AT=$(( ${SLURM_JOB_END_TIME:-$(($(date +%s)+86000))} - 1200 ))
srun torchrun --standalone --nproc-per-node=8 train/train_b08.py --output-dir run
if test -s "run/continue-$SLURM_JOB_ID"; then
  test ! -e run/final.pt
  test "${1:-0}" -lt 2
  sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" launch.sbatch "$(( ${1:-0} + 1 ))" | tee "continuation-$SLURM_JOB_ID.id"
  exit 0
fi
test -s run/final.pt
srun torchrun --standalone --nproc-per-node=8 train/compare_val.py --rope B08 --out metrics --checkpoint run/final.pt
python -B verify.py
echo "B08 complete job=$SLURM_JOB_ID $(date -Is)"
