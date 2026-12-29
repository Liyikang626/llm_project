#!/bin/bash
# Run via srun with 4 H100. Stdout carries two archives, stderr carries progress.
set -eo pipefail
umask 077
mode="$1"
case "$mode" in d512|d544|r512) ;; *) exit 2;; esac
work=$(mktemp -d "/tmp/dense_${mode}_${SLURM_JOB_ID}.XXXXXXXX")
cp -r train check_tables.py verify_cuda.py launch.sbatch training.sha256 probe.py reference_model.py probe_reduce.cpp probe_reduce.so validation_rows.csv probe.sbatch probe.sha256 "$work"
cd "$work"
{
echo "work=$work node=$(hostname) job=$SLURM_JOB_ID"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export HOME="$work" TMPDIR="$work" XDG_CACHE_HOME="$work/cache" TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
sha256sum -c training.sha256
sha256sum -c probe.sha256
test "$SLURM_GPUS_ON_NODE" -eq 4
out="runs/$mode/$SLURM_JOB_ID"
python -Bu check_tables.py "$mode"
python -Bu verify_cuda.py "$mode"
torchrun --standalone --nproc-per-node=4 train/train_01b_optimized.py --rope "$mode" --seed 42 --steps 3815 --output-dir "$out"
test -s "$out/final.pt"
torchrun --standalone --nproc-per-node=4 train/compare_val.py --out metrics --checkpoint "$out/final.pt"
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
python -Bu probe.py "$mode" 2>&1 | tee "probe-$SLURM_JOB_ID.log"
sha256sum "$out"/final.pt "amplitudes/$mode.npz" > "checks-$mode.sha256"
} >&2
tar -cf - "probe-$SLURM_JOB_ID.log" "checks-$mode.sha256" "$out/recipe.json" "$out/train.jsonl" metrics/*.csv metrics/*.json amplitudes/*.npz "$out/final.pt" | base64
