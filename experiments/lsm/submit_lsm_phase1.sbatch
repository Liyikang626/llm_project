#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:8
#SBATCH --time=04:00:00
#SBATCH --job-name=a3-lsm-v2
#SBATCH --output=lsm-phase1-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export NPROC_PER_NODE=${SLURM_GPUS_ON_NODE:-8}
export RUN_ROOT=${RUN_ROOT:-runs/lsm_phase1}
srun bash run_lsm_phase1.sh "$@"
