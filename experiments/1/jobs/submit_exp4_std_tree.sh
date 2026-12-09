#!/bin/bash
# Fan out Exp 4 STANDARD tree runs, one per dataset, each pinned to a verified
# EPYC 7F72 (48c) batch node -- same node class as the PA tree runs so the
# PA/Std latency ratio isolates the method, not the machine.
# The batch queue is currently saturated; jobs will sit in Q -- that is fine.
set -euo pipefail
PBS="experiments/1/jobs/exp4_std_tree.pbs"

# dataset -> pinned 7F72 host (same hosts as submit_cpu_genoa.sh; verify free)
declare -A HOST=(
  [nsl-kdd]=n031
  [cic-ids-2017]=n038
  [unsw-nb15]=n039
  [cse-cic-ids2018]=n035
)

for ds in "${!HOST[@]}"; do
    h="${HOST[$ds]}"
    jid=$(qsub -N "exp4_std_${ds}" \
               -o "exp4_std_${ds}.log" \
               -v "DATASET=${ds}" \
               -l "select=1:ncpus=36:mem=128gb:host=${h}" \
               "$PBS")
    echo "submitted exp4-std $ds -> $h  ($jid)"
done
echo "Watch: qstat -u \$USER"
