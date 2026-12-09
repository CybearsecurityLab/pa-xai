#!/bin/bash
# Direct run on gpu001 (PBS-down node, idle P100s) — authorized pattern.
set -uo pipefail
cd /home/orojoa/pa-xai || exit 1
export CUDA_VISIBLE_DEVICES=0
echo "=== hardened adaptive attack on $(hostname) at $(date) ==="
uv run --no-sync python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
uv run --no-sync python experiments/2/exp_adaptive_attack.py \
    --datasets cic-ids-2017 nsl-kdd \
    --num-samples 200 --num-steps 100 --ig-n-steps 50 \
    --seeds 42 43 44 45 46 --path-steps 8 --topk 5
echo "=== hardened adaptive attack DONE at $(date) ==="
