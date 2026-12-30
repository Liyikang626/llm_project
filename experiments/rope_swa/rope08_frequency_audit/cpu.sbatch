#!/bin/bash
#SBATCH --job-name=rope08-C-a-rho-CPU
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=3
#SBATCH --ntasks=24
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=00:24:00
#SBATCH --output=logs/cpu-%j.out
#SBATCH --error=logs/cpu-%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source /etc/llm-cluster/proxy-direct.sh
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""
sha256sum -c cpu.sha256
test "$(git rev-parse HEAD)" = "$(cat submitted_commit.txt)"
c++ -O3 -std=c++17 -fPIC -shared -fopenmp ../rope08/reduce.cpp -o reduce.so
args=()
if [[ -n ${RESUME_FROM:-} ]]; then args+=(--resume-from "$RESUME_FROM"); fi
python -Bu cpu_measure.py --output "runs/$SLURM_JOB_ID" "${args[@]}"
test -s "runs/$SLURM_JOB_ID/completed.json"
echo "DONE CPU $(date -Is)"
