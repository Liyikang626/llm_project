#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --job-name=rope-early400
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100:4
#SBATCH --qos=normal
#SBATCH --time=00:15:00
#SBATCH --output=replay-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/llm-conda.sh
conda activate llmenv
export SWANLAB_MODE=offline OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
out="$PWD/weights-$SLURM_JOB_ID"
mkdir "$out"
# Leave --steps at 3815 to preserve the sampling order, 382-step warmup and decay.
# Insert a single synchronized exit just after the normal step-400 weight save.
python -B - <<'PY'
from pathlib import Path
src=Path.home()/'projects/assignment-3/trajectory-01b-oeOuUUtx/src/train_01b_optimized.py'
text=src.read_text()
needle='            save_checkpoint(sharded, args, opts, recipe, name, step)\n'
assert text.count(needle)==1
extra=('        if step == 400:\n'
       '            if rank == 0:\n'
       '                swanlab.finish()\n'
       '            dist.barrier()\n'
       '            return\n')
Path('train_prefix.py').write_text(text.replace(needle,needle+extra))
PY
src="$HOME/projects/assignment-3/trajectory-01b-oeOuUUtx/src"
sha256sum "$src"/*.py train_prefix.py > "sources-$SLURM_JOB_ID.sha256"
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
srun torchrun --standalone --nproc_per_node=4 train_prefix.py --rope partial --seed 42 --steps 3815 --output-dir "$out" --checkpoint-every 10 --checkpoint-steps 1 5 25 382
test "$(find "$out" -name '*.pt' | wc -l)" -eq 45
