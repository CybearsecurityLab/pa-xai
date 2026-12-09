#!/bin/bash
# Exp 3 (medoid-SHAP quality) driver for direct run on gpu001 (idle P100s).
# DNN uses the GPU (DeepExplainer); RF/XGB use the node's CPUs (TreeExplainer).
set -uo pipefail
cd /home/orojoa/pa-xai || exit 1
export CUDA_VISIBLE_DEVICES=0
echo "=== exp3 on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
uv run --no-sync python experiments/1/table1_validation/exp3_medoid_quality.py \
    --datasets nsl-kdd cic-ids-2017 \
    --models dnn rf xgb \
    --n-instances 500
echo "=== exp3 DONE at $(date) ==="
