#!/bin/bash
# From the head node, in a private mktemp folder. The task source stays read only.
set -eo pipefail
umask 077
mode="$1"
dst=$PWD
cd "$2"
srun --partition=gpu --qos=normal -J "dense-$mode" --nodes=1 -n 1 -c 10 --mem=96G --gres=gpu:h100:4 -t 00:42:00 bash -s "$mode" < "$dst/scratch_run.sh" | base64 -d | tar -C "$dst" -xf -
cd "$dst"
sha256sum -c "checks-$mode.sha256"
