#!/usr/bin/env bash
# Run the whole pipeline at toy size on one GPU before spending the real allocation.
# Takes a few minutes and writes to a throwaway run directory.
#
#   sh_dev -p gpu -G 1 -t 1:00:00
#   ./scripts/sherlock/smoke.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"

export RUN_NAME="${RUN_NAME:-smoke}"
export SHARDS=2
export TASKS_PER_SHARD=1
export PRAGMATIC_SAMPLES="${PRAGMATIC_SAMPLES:-4}"
export ESTIMATOR_SAMPLES="${ESTIMATOR_SAMPLES:-4}"
export SEED_BASE="${SEED_BASE:-90000}"
source "$HERE/config.sh"

echo "smoke run into $RUN (2 shards x 1 task, both on this GPU, in sequence)"
rm -rf "$RUN"
mkdir -p "$RUN/logs"

for shard in 0 1; do
  echo "::: shard $shard :::"
  REPO="$REPO" bash "$HERE/shard.sh" "$shard"
  tail -3 "$RUN/logs/shard-$shard.log"
done

echo "::: aggregate :::"
"$RUNNER" uv run python "$HERE/aggregate.py" --run-dir "$RUN" --draws 200

echo
echo "smoke run finished. If the table above printed bits and baseline intervals,"
echo "the pipeline is sound; submit the real sweep with ./scripts/sherlock/submit.sh"
