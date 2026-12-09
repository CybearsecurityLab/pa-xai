#!/bin/bash
# Sequential gpu001 chain so no two CPU-heavy explain jobs run concurrently on
# the same node (concurrent LIME oversubscribes SMT and corrupts latency -- the
# documented contention artifact). Order:
#   1. wait for the running Exp-3 process to finish
#   2. Exp 5  — old-code hardware-confound baseline (worktree, 200 samples, 2 ds)
#   3. Exp 4  — STANDARD DNN explainers, current code (results/normal, 2 ds)
# All on GPU 0. Logs under results/table1_validation/.
set -uo pipefail
LOGDIR=/home/orojoa/pa-xai/experiments/1/results/table1_validation

echo "=== chain start on $(hostname) at $(date) ==="
# 1. wait for exp3
while pgrep -f "exp3_medoid_quality.py" >/dev/null 2>&1; do sleep 30; done
echo "exp3 finished; starting exp5 at $(date)"

# 2. Exp 5 old-code baseline (worktree)
GPU=0 NSAMPLES=200 DATASETS="nsl-kdd cic-ids-2017" \
  bash /home/orojoa/pa-xai-oldbaseline/run_exp5_oldcode.sh \
  > "$LOGDIR/exp5_oldcode.log" 2>&1
echo "exp5 finished at $(date); starting exp4-std-dnn"

# 3. Exp 4 standard DNN (current code)
cd /home/orojoa/pa-xai || exit 1
GPU=0 bash experiments/1/table1_validation/run_exp4_std_dnn_gpu001.sh \
  --datasets nsl-kdd cic-ids-2017 \
  > "$LOGDIR/exp4_std_dnn.log" 2>&1
echo "=== chain DONE at $(date) ==="
