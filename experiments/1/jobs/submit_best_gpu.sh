#!/bin/bash
# =====================================================================
# Pick the best FREE node in the `gpu` queue and submit the explain job to it.
#
# Compute-factor ranking (higher = better; see the gpu-node-hardware memory):
#   gpu004, gpu005  V100-PCIE-32GB  sm_70   -> 5
#   gpu003          V100-PCIE-16GB  sm_70   -> 4
#   gpu001, gpu002  P100-PCIE-16GB  sm_60   -> 2
# Among free nodes we take the highest rank, breaking ties by most free GPUs.
# The env (torch cu126) runs on both P100 (sm_60) and V100 (sm_70).
#
# Usage:  bash experiments/1/jobs/submit_best_gpu.sh
# =====================================================================
set -euo pipefail

declare -A RANK=( [gpu001]=2 [gpu002]=2 [gpu003]=4 [gpu004]=5 [gpu005]=5 )

best_node=""; best_rank=-1; best_free=0

# freegpus columns: Node Total InUse Free Queue
while read -r node total inuse free queue; do
    [[ "${queue:-}" == "gpu" ]] || continue          # only the gpu queue
    [[ "${free:-0}" =~ ^[0-9]+$ ]] || continue
    (( free > 0 )) || continue
    r=${RANK[$node]:-0}
    if (( r > best_rank )) || { (( r == best_rank )) && (( free > best_free )); }; then
        best_node=$node; best_rank=$r; best_free=$free
    fi
done < <(freegpus)

if [[ -z "$best_node" ]]; then
    echo "No free GPUs in the gpu queue right now. Try again later (freegpus)." >&2
    exit 1
fi

ngpus=$(( best_free >= 2 ? 2 : 1 ))    # harness uses up to 2 GPUs (IG || DeepLIFT)
echo "Best free gpu-queue node: $best_node (rank $best_rank, ${best_free} free) -> requesting ngpus=$ngpus"

set -x
qsub -l "select=1:host=${best_node}:ncpus=32:ngpus=${ngpus}:mem=128gb" \
     experiments/1/jobs/rerun_pa_explain.pbs
