#!/usr/bin/env bash
# Run E/F/G/H sequentially on one node, preserving the sampling budget and LR schedule.
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${PYTHON:-python}
nproc=${NPROC_PER_NODE:-8}
tiny=0
for opt in "$@"; do
    case "$opt" in
        --tiny) tiny=1 ;;
        --variant|--variant=*|--output-dir|--output-dir=*) echo 'Use RUN_ROOT or src/train_lsm_v3.py directly.' >&2; exit 2 ;;
    esac
done
if [[ $tiny == 1 ]]; then root=${RUN_ROOT:-runs/v3_tiny}; else root=${RUN_ROOT:-runs/lsm_v3_3815}; fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONUNBUFFERED=1
for variant in E F G H; do
    args=(--variant "$variant" --output-dir "$root" "$@")
    if [[ "${AUTO_RESUME:-0}" == 1 && -f "$root/$variant/checkpoints/latest.json" ]]; then
        args+=(--resume)
    fi
    echo "== $variant · $root · $(date) =="
    if [[ $tiny == 1 ]]; then
        "$python_bin" src/train_lsm_v3.py "${args[@]}"
    else
        "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$nproc" \
            src/train_lsm_v3.py "${args[@]}"
    fi
done
ref=("$root")
if [[ -n "${BASELINE_B:-}" ]]; then ref+=(--baseline "$BASELINE_B"); fi
"$python_bin" compare_v3.py "${ref[@]}"
