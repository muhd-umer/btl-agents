#!/usr/bin/env bash
# One shard: sample -> measure -> baselines, on whichever GPU is visible. Also standalone,
# to redo one shard:  sh_dev -p gpu -G 1 -t 8:00:00 && ./scripts/sherlock/shard.sh 3
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"
source "$HERE/config.sh"

SHARD="${1:?usage: shard.sh <index>}"
SEED=$(( SEED_BASE + SHARD ))
OUT="$RUN/shard-$SHARD"
LOG="$RUN/logs/shard-$SHARD.log"
mkdir -p "$OUT" "$RUN/logs"

# APPTAINERENV_ survives --cleanenv; batch invariance silently not reaching the container
# would void every score
export PYTHONPATH="$REPO" APPTAINERENV_PYTHONPATH="$REPO"
export VLLM_BATCH_INVARIANT=1 APPTAINERENV_VLLM_BATCH_INVARIANT=1
export SINGULARITYENV_PYTHONPATH="$REPO" SINGULARITYENV_VLLM_BATCH_INVARIANT=1
export COLUMNS=200
cd "$REPO" || exit 1

say() { echo "::: $(date -Is) shard $SHARD $* :::" >> "$LOG"; }

step() {
  local name=$1 marker=$2; shift 2
  if [ -e "$OUT/$marker" ]; then
    say "SKIP $name (found $marker)"
    return 0
  fi
  say "START $name"
  local start=$(date +%s)
  "$RUNNER" uv run python "$@" >> "$LOG" 2>&1
  local rc=$?
  say "END $name exit=$rc after $(( $(date +%s) - start ))s"
  return $rc
}

INSIDE=$("$RUNNER" uv run python -c "import os; print(os.environ.get('VLLM_BATCH_INVARIANT'))" 2>/dev/null | tr -d '\r\n ')
if [ "$INSIDE" != "1" ]; then
  say "ABORT: VLLM_BATCH_INVARIANT is '$INSIDE' inside the container, not 1"
  echo "shard $SHARD: VLLM_BATCH_INVARIANT did not reach the container (got '$INSIDE')." >&2
  echo "Scores would drift across batch compositions by more than the effect measured." >&2
  echo "Check whether .sherlock_env/run.sh passes --cleanenv." >&2
  exit 1
fi

say "begin  seed=$SEED tasks=$TASKS_PER_SHARD model=$MODEL" \
    "gpu=${CUDA_VISIBLE_DEVICES:-all} host=$(hostname)"

EXISTING="$OUT/sample/tasks.json"
if [ -f "$EXISTING" ]; then
  HAVE=$("$RUNNER" uv run python -c \
    "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$EXISTING" \
    2>/dev/null | tr -d '\r\n ')
  if [ "$HAVE" != "$TASKS_PER_SHARD" ]; then
    say "ABORT: $EXISTING holds $HAVE tasks, this run wants $TASKS_PER_SHARD"
    echo "shard $SHARD: $OUT/sample holds $HAVE tasks, not $TASKS_PER_SHARD." >&2
    echo "Delete $OUT or pick a different RUN_NAME." >&2
    exit 1
  fi
fi

step sample sample/draws.parquet experiments/sample.py \
  seed="$SEED" num_tasks="$TASKS_PER_SHARD" \
  engine.model="$MODEL" engine.gpu_memory_utilization="$GPU_MEM_UTIL" \
  estimator.samples="$ESTIMATOR_SAMPLES" dialogue.budget="$BUDGET" \
  hydra.run.dir="$OUT/sample" || { say "sample failed; stopping shard"; exit 1; }

step measure measure/likelihoods.parquet experiments/measure.py \
  seed="$SEED" draws_dir="$OUT/sample" \
  engine.model="$MODEL" engine.gpu_memory_utilization="$GPU_MEM_UTIL" \
  estimator.samples="$ESTIMATOR_SAMPLES" dialogue.budget="$BUDGET" \
  pragmatic.samples="$PRAGMATIC_SAMPLES" pragmatic.fit_draws_dir="$OUT/fit" \
  hydra.run.dir="$OUT/measure" || { say "measure failed; stopping shard"; exit 1; }

step baselines baselines/decisions.parquet experiments/baselines.py \
  seed="$SEED" draws_dir="$OUT/sample" \
  engine.model="$MODEL" engine.gpu_memory_utilization="$GPU_MEM_UTIL" \
  dialogue.budget="$BUDGET" \
  hydra.run.dir="$OUT/baselines" || { say "baselines failed"; exit 1; }

# the decoder check does not vary by shard
if [ "$SHARD" = "0" ]; then
  step controls controls/controls.json experiments/controls.py \
    seed="$SEED" draws_dir="$OUT/sample" \
    engine.model="$MODEL" engine.gpu_memory_utilization="$GPU_MEM_UTIL" \
    dialogue.budget="$BUDGET" \
    hydra.run.dir="$OUT/controls" || say "controls failed; the sweep itself is unaffected"
fi

say "done"
touch "$OUT/SHARD_COMPLETE"
