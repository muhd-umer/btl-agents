#!/usr/bin/env bash
# Submit the sweep: one node, eight GPUs, one shard pinned to each.
#
#   ./scripts/sherlock/submit.sh              # uses config.sh
#   TASKS_PER_SHARD=25 ./scripts/sherlock/submit.sh
#   DRY_RUN=1 ./scripts/sherlock/submit.sh    # print the plan and the sbatch line only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"
source "$HERE/config.sh"

[ -x "$RUNNER" ] || { echo "no container runner at $RUNNER" >&2; exit 1; }
[ -d "$REPO/experiments" ] || { echo "no experiments/ under $REPO" >&2; exit 1; }

KEYS="SHARDS|TASKS_PER_SHARD|SEED_BASE|MODEL|PRAGMATIC_SAMPLES|ESTIMATOR_SAMPLES|BUDGET|GPU_MEM_UTIL"
settings() {
  for key in SHARDS TASKS_PER_SHARD SEED_BASE MODEL PRAGMATIC_SAMPLES \
             ESTIMATOR_SAMPLES BUDGET GPU_MEM_UTIL; do
    echo "$key=${!key}"
  done
}

if [ -f "$RUN/run_config.txt" ]; then
  BEFORE=$(grep -E "^($KEYS)=" "$RUN/run_config.txt")
  if [ "$BEFORE" != "$(settings)" ]; then
    echo "$RUN was built under different settings:" >&2
    diff <(echo "$BEFORE") <(settings) | sed 's/^/  /' >&2 || true
    echo "Pick a different RUN_NAME, or delete $RUN to start over." >&2
    exit 1
  fi
  echo "note: resuming $RUN; finished steps will be skipped, not redone"
elif [ -d "$RUN" ] && [ -n "$(ls -A "$RUN" 2>/dev/null)" ]; then
  echo "note: $RUN exists but records no settings; steps will be skipped on sight"
fi

echo "::: what this buys :::"
"$RUNNER" uv run python "$HERE/sizing.py" \
  --shards "$SHARDS" --tasks-per-shard "$TASKS_PER_SHARD"
echo

ARGS=(
  --partition "$PARTITION"
  --gpus "$SHARDS"
  --constraint "$GPU_CONSTRAINT"
  --time "$TIME_LIMIT"
  --cpus-per-task "$CPUS_PER_TASK"
  --mem "$NODE_MEM"
  --output "$RUN/logs/slurm-%j.out"
  --export "ALL,REPO=$REPO"
)
[ -n "$ACCOUNT" ] && ARGS+=(--account "$ACCOUNT")
ARGS+=("$HERE/sweep.sbatch")

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "DRY RUN, would submit:"
  echo "  sbatch ${ARGS[*]}"
  exit 0
fi

mkdir -p "$RUN/logs"
{
  echo "submitted $(date -Is)"
  settings
  echo "TIME_LIMIT=$TIME_LIMIT"
  echo "RUN=$RUN"
  echo "git=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$RUN/run_config.txt"

JOB=$(sbatch --parsable "${ARGS[@]}")
echo "submitted job $JOB  ($SHARDS shards x $TASKS_PER_SHARD tasks on one node)"
echo
echo "watch:   ./scripts/sherlock/status.sh"
echo "results: $RUN/aggregate.json  (the job aggregates itself when the shards finish)"
