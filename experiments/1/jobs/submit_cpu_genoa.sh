#!/bin/bash
# =====================================================================
# Consistent-hardware CPU fan-out: run every dataset's tree (RF/XGB) PA
# explanations on the SAME CPU model + core count so their latencies are
# directly comparable for the paper.
#
# WHY: the batch pool is heterogeneous (Intel Broadwell 36c ... AMD EPYC
# Rome/Milan/Genoa 48-192c) and shared. LIME's many-threaded per-instance
# workload is both CPU-model- and contention-sensitive, so mixing nodes made
# the same method read 8ms on one node and 740ms on another. Fix: pin each
# dataset to a distinct free node of ONE identical model + core count.
#
# NOTE: the newest/fastest AMD nodes (EPYC 9654 Genoa n097-n102, EPYC 7763/7662
# n044-n059, Intel n001-n018) are all in GROUP-OWNED queues (maggard/hu/craven/
# reynolds/cray) -- NOT sanctioned without HPRCS approval, same policy as the
# condo GPU nodes. Within the sanctioned `batch` queue the fastest consistent
# model is the AMD EPYC 7F72 (48c, ~1TB RAM) high-frequency Zen2 part -- this is
# the n031-class node that produced our FAST numbers. All 4 pinned hosts below
# are verified EPYC 7F72 / 48c / batch / free.
#
# Confirm hosts free first:  pbsnodes n031 | grep -E "state|queue"
# Usage:  bash experiments/1/jobs/submit_cpu_genoa.sh
# =====================================================================
set -euo pipefail

PBS="experiments/1/jobs/rerun_pa_explain_cpu.pbs"

# dataset -> pinned host (all AMD EPYC 7F72, 48 cores, batch queue, verified free)
declare -A HOST=(
  [nsl-kdd]=n031
  [cic-ids-2017]=n038
  [unsw-nb15]=n039
  [cse-cic-ids2018]=n035
)

for ds in "${!HOST[@]}"; do
    h="${HOST[$ds]}"
    jid=$(qsub -N "pa_genoa_${ds}" \
               -o "pa_genoa_${ds}.log" \
               -v "DATASET=${ds}" \
               -l "select=1:ncpus=36:mem=128gb:host=${h}" \
               "$PBS")
    echo "submitted $ds -> $h  ($jid)"
done
echo "Watch: qstat -u \$USER   |   tail -f pa_genoa_<dataset>.log"
