#!/bin/bash
#SBATCH --job-name=btl-stopping
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=8
#SBATCH --constraint=GPU_SKU:H100_SXM5
#SBATCH --time=02:00:00
#SBATCH --mem=132G
#SBATCH --output=slurm-btl-stopping-%j.out
set -uo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO/scripts/sherlock/config.sh" ]; then
  echo "no config.sh under $REPO; submit from the repo root or export REPO" >&2
  exit 1
fi
source "$REPO/scripts/sherlock/config.sh"
cd "$REPO" || exit 1

SCALE_RUN="${SCALE_RUN:-$REPO/outputs/scale-v1}"
STOP_RUN="${STOP_RUN:-$REPO/outputs/${STOP_NAME:-stopping-v1}}"
STOP_TASKS="${STOP_TASKS:-5}"
STOP_ROUNDS="${STOP_ROUNDS:-3}"
STOP_ROLLOUTS="${STOP_ROLLOUTS:-4}"
STOP_LOOKAHEAD="${STOP_LOOKAHEAD:-2}"
STOP_LAMBDAS="${STOP_LAMBDAS:-[-1.0,0.0,0.0002,0.0005,0.001,0.002,0.004]}"
mkdir -p "$STOP_RUN/logs"

MAIN="$STOP_RUN/logs/sweep.log"
say() { echo "::: $(date -Is) $* :::" | tee -a "$MAIN"; }

say "job ${SLURM_JOB_ID:-local} on $(hostname): $SHARDS shards x $STOP_TASKS tasks"
say "tasks from $SCALE_RUN, lookahead $STOP_LOOKAHEAD, $STOP_ROLLOUTS rollouts"

VISIBLE=$("$RUNNER" uv run python -c "import torch; print(torch.cuda.device_count())" \
  2>/dev/null | tr -d '\r\n ')
[ -n "$VISIBLE" ] || VISIBLE=0
if [ "$VISIBLE" -lt "$SHARDS" ]; then
  say "ABORT: $SHARDS shards but torch sees $VISIBLE usable GPUs"
  exit 1
fi

PER_SHARD_THREADS=$(( ${SLURM_CPUS_PER_TASK:-$CPUS_PER_TASK} / SHARDS ))
[ "$PER_SHARD_THREADS" -lt 1 ] && PER_SHARD_THREADS=1
export OMP_NUM_THREADS="$PER_SHARD_THREADS" APPTAINERENV_OMP_NUM_THREADS="$PER_SHARD_THREADS"
export PYTHONPATH="$REPO" APPTAINERENV_PYTHONPATH="$REPO"
export VLLM_BATCH_INVARIANT=1 APPTAINERENV_VLLM_BATCH_INVARIANT=1
export SINGULARITYENV_PYTHONPATH="$REPO" SINGULARITYENV_VLLM_BATCH_INVARIANT=1
export COLUMNS=200

declare -a PIDS=()
for shard in $(seq 0 $(( SHARDS - 1 ))); do
  draws="$SCALE_RUN/shard-$shard/sample"
  if [ ! -f "$draws/tasks.json" ]; then
    say "shard $shard has no tasks under $draws; skipping"
    continue
  fi
  out="$STOP_RUN/shard-$shard"
  if [ -f "$out/stopping.parquet" ]; then
    say "shard $shard already finished; skipping"
    continue
  fi
  CUDA_VISIBLE_DEVICES="$shard" "$RUNNER" uv run python experiments/stopping.py \
    seed="$(( SEED_BASE + shard ))" draws_dir="$draws" \
    engine.model="$MODEL" engine.gpu_memory_utilization="$GPU_MEM_UTIL" \
    dialogue.budget="$BUDGET" \
    stopping.tasks="$STOP_TASKS" stopping.rounds="$STOP_ROUNDS" \
    stopping.rollouts="$STOP_ROLLOUTS" stopping.lookahead="$STOP_LOOKAHEAD" \
    "stopping.lambdas=$STOP_LAMBDAS" \
    hydra.run.dir="$out" >> "$STOP_RUN/logs/shard-$shard.log" 2>&1 &
  pid=$!
  PIDS+=("$pid")
  say "shard $shard -> gpu $shard (pid $pid)"
  sleep 20
done

FAILED=0
for index in "${!PIDS[@]}"; do
  wait "${PIDS[$index]}" || FAILED=$(( FAILED + 1 ))
done
say "$(( ${#PIDS[@]} - FAILED )) of ${#PIDS[@]} shards finished"

say "pooling"
"$RUNNER" uv run python scripts/sherlock/stopping_pool.py --run-dir "$STOP_RUN" 2>&1 \
  | tee -a "$MAIN"
say "done; results in $STOP_RUN/stopping_pooled.json"
exit 0
