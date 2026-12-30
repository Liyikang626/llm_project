#!/bin/bash
#SBATCH --job-name=rope08-C-a-rho
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
source /etc/llm-cluster/proxy-direct.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
sha256sum -c evaluation.sha256
test "$(git rev-parse HEAD)" = "$(cat submitted_commit.txt)"+c++ -O3 -std=c++17 -fPIC -shared -fopenmp ../rope08/reduce.cpp -o reduce.so
srun python -Bu measure.py --plan plan.json --output "runs/$SLURM_JOB_ID"
test -s "runs/$SLURM_JOB_ID/completed.json"
echo "DONE $(date -Is)"
