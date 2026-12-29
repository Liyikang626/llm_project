#!/bin/bash
#SBATCH -p gpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --job-name=rope-tables
#SBATCH --output=tables-%j.log
set -eo pipefail
umask 077
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python src/export.py --out private --skip-archive --rows "${1:-32}"
python src/publish_tables.py --origin private --out data --no-zip
ls -lh data
