#!/bin/bash
# Background watcher: wait until a sanctioned batch EPYC 7F72 (48c) node has
# >=36 genuinely-free cores (lightly loaded => no SMT physical oversubscription),
# then submit cic-ids-2017 + unsw-nb15 tree runs pinned to it (both sequential,
# holding the 36-core allocation the whole time). Exits after submitting.
set -uo pipefail
cd /home/orojoa/pa-xai
PBS="experiments/1/jobs/rerun_pa_explain_cpu.pbs"
deadline=$(( $(date +%s) + 24*3600 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  best=$(pbsnodes -a 2>/dev/null | awk '
    /^[^ ]/{node=$1}
    /queue = /{q=$3}
    /resources_available.ncpus =/{nc=$3}
    /resources_assigned.ncpus =/{asg=$3}
    /state = /{st=$3}
    /^$/{
      if(node~/^n[0-9]/ && q=="batch" && st=="free" && nc=="48"){
        free=nc-asg; if(free>=36) print free, node
      }
      node=q=nc=asg=st=""
    }' | sort -rn | head -1)
  if [ -n "$best" ]; then
    host=$(echo "$best" | awk '{print $2}'); freec=$(echo "$best" | awk '{print $1}')
    jid=$(qsub -N "pa_7f72_cicunsw" -o "pa_7f72_cicunsw.log" \
               -v "DATASET=cic-ids-2017 unsw-nb15" \
               -l "select=1:ncpus=36:mem=128gb:host=${host}" "$PBS")
    echo "FOUND $host (${freec} free) -> submitted $jid (cic-ids-2017 + unsw-nb15)"
    exit 0
  fi
  sleep 300
done
echo "TIMEOUT: no lightly-loaded 7F72 node in 24h"
exit 1
