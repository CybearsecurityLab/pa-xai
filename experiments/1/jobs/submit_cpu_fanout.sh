#!/bin/bash
# =====================================================================
# Multi-node fan-out: submit one CPU job PER DATASET so they run
# concurrently across the batch queue's 84 regular nodes (~4x wall-clock
# vs one node doing all datasets sequentially). Results merge by dataset
# key into results/protocol-aware (append-safe all_results.json).
#
# No MPI — the datasets are independent, so independent jobs are the
# simplest, lowest-risk parallelism. Each job trains+explains RF/XGB for
# its dataset on one 36-core node.
#
# Usage:  bash experiments/1/jobs/submit_cpu_fanout.sh
# =====================================================================
set -euo pipefail

DATASETS=(nsl-kdd cic-ids-2017 unsw-nb15 cse-cic-ids2018)
PBS="experiments/1/jobs/rerun_pa_explain_cpu.pbs"

for ds in "${DATASETS[@]}"; do
    jid=$(qsub -N "pa_cpu_${ds}" \
               -o "pa_cpu_${ds}.log" \
               -v "DATASET=${ds}" \
               "$PBS")
    echo "submitted $ds -> $jid"
done
echo "Watch: qstat -u \$USER   |   tail -f pa_cpu_<dataset>.log"
