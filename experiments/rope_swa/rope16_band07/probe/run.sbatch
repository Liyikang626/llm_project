#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --job-name=band07-probe
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=probe-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c code.sha256
g++ -O3 -fPIC -fopenmp -std=c++17 -shared probe_reduce.cpp -o probe_reduce.so
python -Bu probe.py I
python -Bu export.py
sha256sum amplitudes/I.npz heads.csv frequencies.csv by_layer.csv distribution.csv > results.sha256
