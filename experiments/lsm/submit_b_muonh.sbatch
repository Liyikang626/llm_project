#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:8
#SBATCH --time=00:50:00
#SBATCH --job-name=a3-b-muonh
#SBATCH --output=b-muonh-%j.log
set -eo pipefail
source /etc/profile.d/llm-conda.sh
conda activate llmenv
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
if [[ "${SLURM_GPUS_ON_NODE:-8}" != 8 ]]; then exit 2; fi
train_b_muonh() {
    srun python -m torch.distributed.run --standalone --nproc_per_node=8 src/train_b_muonh.py \
        --variant B --steps 3815 --seed 42 --probe-pairs 8 "$@"
}
if [[ "${AUTO_RESUME:-0}" == 1 ]]; then
    train_b_muonh --every 50 --resume --output-dir runs/b_muonh_3815
else
    train_b_muonh --every 2 --stop-after 2 --output-dir "runs/smoke-$SLURM_JOB_ID"
    train_b_muonh --every 50 --output-dir runs/b_muonh_3815
fi
