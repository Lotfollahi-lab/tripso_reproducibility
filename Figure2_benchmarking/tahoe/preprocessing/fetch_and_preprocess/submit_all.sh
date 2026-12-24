#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Submit the worker array, then a reduce job that starts only when the whole
# array has finished. Captures the array's numeric job id so the dependency is
# robust (no reliance on job-name matching).
#
# Usage:  bash submit_all.sh
# ---------------------------------------------------------------------------
set -euo pipefail

OUT=$(bsub < submit_hvg_worker.bsub)
echo "$OUT"
JID=$(echo "$OUT" | grep -oP 'Job <\K[0-9]+')
if [ -z "${JID:-}" ]; then
  echo "Could not parse worker job id; submit reduce manually." >&2
  exit 1
fi
echo "worker array job id: $JID"

bsub -w "done($JID)" < submit_hvg_reduce.bsub
echo "reduce job submitted; it will start after array $JID completes."
