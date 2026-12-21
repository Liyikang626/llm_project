#!/usr/bin/env bash
# One machine. Keep the same number of ranks across all variants.
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${PYTHON:-python}
root=${RUN_ROOT:-runs/lsm_phase1}
nproc=${NPROC_PER_NODE:-8}
small=0
for opt in "$@"; do
    case "$opt" in
        --tiny) small=1 ;;
        --variant|--variant=*|--output-dir|--output-dir=*)
            echo 'Use RUN_ROOT for the suite or src/train_lsm_01b.py for one group.' >&2; exit 2 ;;
    esac
done
if [[ $small == 1 && -z "${RUN_ROOT:-}" ]]; then root=runs/lsm_tiny; fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} PYTHONUNBUFFERED=1
for variant in A B C D; do
    args=("$@")
    if [[ "${AUTO_RESUME:-0}" == 1 && -f "$root/$variant/checkpoints/latest.json" ]]; then
        args+=(--resume)
    fi
    echo "== $variant · $root =="
    if [[ $small == 1 ]]; then
        "$python_bin" src/train_lsm_01b.py --variant "$variant" --output-dir "$root" "${args[@]}"
    else
        "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$nproc" \
            src/train_lsm_01b.py --variant "$variant" --output-dir "$root" "${args[@]}"
    fi
done
"$python_bin" compare_lsm.py "$root"
