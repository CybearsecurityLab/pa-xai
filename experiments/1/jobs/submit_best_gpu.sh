#!/bin/bash
# =====================================================================
# Submit the explain job to the best usable node in the `gpu` queue.
#
# Node usability is read from PBS (`pbsnodes`), NOT `freegpus`: freegpus reads
# live nvidia-smi and will report a DOWN node's GPUs as "free" (e.g. gpu001 has
# been state-unknown,down while showing 2 free) — pinning there queues forever.
# A node is usable only if its PBS state is free/job-busy (not down/offline/
# unknown) AND (resources_available.ngpus - resources_assigned.ngpus) >= NGPUS.
#
# Compute-factor ranking (see gpu-node-hardware memory):
#   gpu004, gpu005  V100-32GB sm_70 -> 5 ; gpu003 V100-16GB -> 4 ; gpu001/2 P100 -> 2
#
# If a usable node exists we host-pin to the best one; otherwise we submit
# UNPINNED so the scheduler places it on whatever gpu-queue GPU frees next.
#
# Usage:  bash experiments/1/jobs/submit_best_gpu.sh [NGPUS]   (default NGPUS=1)
# =====================================================================
set -euo pipefail

NGPUS="${1:-1}"
declare -A RANK=( [gpu001]=2 [gpu002]=2 [gpu003]=4 [gpu004]=5 [gpu005]=5 )
PBS="experiments/1/jobs/rerun_pa_explain.pbs"

best_node=""; best_rank=-1; best_free=0
echo "gpu-queue node status (from PBS):"
for node in gpu001 gpu002 gpu003 gpu004 gpu005; do
    info=$(pbsnodes "$node" 2>/dev/null) || { echo "  $node  (no pbsnodes info)"; continue; }
    state=$(echo "$info"  | awk -F'= ' '/^ *state =/        {print $2; exit}')
    avail=$(echo "$info"  | awk -F'= ' '/resources_available.ngpus/ {print $2+0; exit}')
    asgn=$( echo "$info"  | awk -F'= ' '/resources_assigned.ngpus/  {print $2+0; exit}')
    avail=${avail:-0}; asgn=${asgn:-0}
    free=$(( avail - asgn ))
    usable="no"
    case "$state" in *down*|*offline*|*unknown*|*stale*) : ;; *) (( free >= NGPUS )) && usable="yes";; esac
    printf "  %-7s state=%-22s free=%s/%s  usable=%s\n" "$node" "$state" "$free" "$avail" "$usable"
    if [[ "$usable" == "yes" ]]; then
        r=${RANK[$node]:-0}
        if (( r > best_rank )) || { (( r == best_rank )) && (( free > best_free )); }; then
            best_node=$node; best_rank=$r; best_free=$free
        fi
    fi
done

echo
if [[ -n "$best_node" ]]; then
    echo "-> best usable node: $best_node (rank $best_rank) — host-pinning, ngpus=$NGPUS"
    set -x
    qsub -l "select=1:host=${best_node}:ncpus=32:ngpus=${NGPUS}:mem=128gb" "$PBS"
else
    echo "-> no gpu-queue node has $NGPUS free GPU(s) now — submitting UNPINNED to wait in queue"
    set -x
    qsub -l "select=1:ncpus=32:ngpus=${NGPUS}:mem=128gb" "$PBS"
fi
