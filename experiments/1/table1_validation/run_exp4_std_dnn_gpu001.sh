#!/bin/bash
# Exp 4 — STANDARD (non-PA) DNN explainers on gpu001 (idle P100), same optimized
# codebase as the PA runs. --xai-mode n = standard path. Writes results/normal/.
# $@ = extra args (e.g. --datasets ...). Uses GPU 1 to avoid contending with an
# Exp-3 run on GPU 0 if one is active.
set -uo pipefail
cd /home/orojoa/pa-xai || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:-1}
echo "=== exp4 std DNN on $(hostname) at $(date)  (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES) ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
uv run --no-sync python experiments/1/main.py \
    --xai-mode n --phase all --models dnn "$@"
echo "=== exp4 std DNN DONE at $(date) ==="
