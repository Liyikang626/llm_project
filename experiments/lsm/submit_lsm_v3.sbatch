#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:8
#SBATCH --time=02:00:00
#SBATCH --job-name=a3-v3-500
#SBATCH --output=v3-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export NPROC_PER_NODE=${SLURM_GPUS_ON_NODE:-8}
export RUN_ROOT=${RUN_ROOT:-runs/lsm_v3_3815}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
if [[ "$NPROC_PER_NODE" != 8 ]]; then echo "This suite needs eight GPUs" >&2; exit 2; fi
if [[ "${V3_SMOKE:-1}" == 1 ]]; then
    echo "== scan checks and H smoke =="
    srun python check_scan_v3.py
    srun python -m torch.distributed.run --standalone --nproc_per_node=8 src/train_lsm_v3.py \
        --output-dir "runs/smoke-$SLURM_JOB_ID" --variant H --steps 3815 --stop-after 2 \
        --probe-pairs 8 --every 2 --seed 42
fi
if [[ $# == 0 ]]; then set -- --steps 3815 --stop-after 500 --every 50 --seed 42 --probe-pairs 8; fi
srun bash run_lsm_v3.sh "$@"
