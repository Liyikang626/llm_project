#!/bin/bash
#SBATCH --job-name=rope-confirm
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=01:45:00
#SBATCH --array=0-3%2
#SBATCH --output=confirm-%A-%a.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
sha256sum -c analysis.sha256 --quiet
mode=$(python3 -B - "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
p=json.load(open('report/selection.json'))
assert p['complete']
print(p[('reference','candidate')[int(sys.argv[1])%2]] if p['repeat'] else 'skip')
PY
)
if [[ "$mode" = skip ]];then echo "Not competitive. No training."; exit 0; fi
seed=$((43+SLURM_ARRAY_TASK_ID/2))
exec bash launch.sbatch "$mode" "$seed"
