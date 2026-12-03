#!/bin/bash
#SBATCH --job-name=btl-scale
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=8
#SBATCH --constraint=GPU_SKU:H100_SXM5
#SBATCH --time=12:00:00
#SBATCH --mem=132G
#SBATCH --output=slurm-btl-scale-%j.out
set -uo pipefail

# One node, one shard pinned per GPU, run concurrently. Each shard logs to its own file
# under $RUN/logs; eight interleaved into this job's .out would be unreadable.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO/scripts/sherlock/config.sh" ]; then
  echo "no config.sh under $REPO; submit from the repo root or export REPO" >&2
  exit 1
fi
source "$REPO/scripts/sherlock/config.sh"
cd "$REPO" || exit 1
mkdir -p "$RUN/logs"

MAIN="$RUN/logs/sweep.log"
say() { echo "::: $(date -Is) $* :::" | tee -a "$MAIN"; }

say "job ${SLURM_JOB_ID:-local} on $(hostname): $SHARDS shards x $TASKS_PER_SHARD tasks"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee -a "$MAIN"

PER_SHARD_THREADS=$(( ${SLURM_CPUS_PER_TASK:-$CPUS_PER_TASK} / SHARDS ))
[ "$PER_SHARD_THREADS" -lt 1 ] && PER_SHARD_THREADS=1
export OMP_NUM_THREADS="$PER_SHARD_THREADS" APPTAINERENV_OMP_NUM_THREADS="$PER_SHARD_THREADS"
export TOKENIZERS_PARALLELISM=false APPTAINERENV_TOKENIZERS_PARALLELISM=false
say "threads per shard $PER_SHARD_THREADS"

say "ensuring $MODEL is cached"
"$RUNNER" uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download('$MODEL')
" >> "$MAIN" 2>&1 || { say "could not fetch $MODEL"; exit 1; }

VISIBLE=$("$RUNNER" uv run python -c "import torch; print(torch.cuda.device_count())" \
  2>/dev/null | tr -d '\r\n ')
[ -n "$VISIBLE" ] || VISIBLE=0
if [ "$VISIBLE" -lt "$SHARDS" ]; then
  say "ABORT: $SHARDS shards but curr. container sees $VISIBLE usable GPUs"
  nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | tee -a "$MAIN"
  exit 1
fi
say "$VISIBLE GPUs visible for $SHARDS shards"

declare -a PIDS=()
for shard in $(seq 0 $(( SHARDS - 1 ))); do
  gpu=$shard
  CUDA_VISIBLE_DEVICES="$gpu" REPO="$REPO" \
    bash "$REPO/scripts/sherlock/shard.sh" "$shard" &
  pid=$!
  PIDS+=("$pid")
  say "shard $shard -> gpu $gpu (pid $pid)"
  [ "$shard" -lt $(( SHARDS - 1 )) ] && sleep 20
done

FAILED=0
for index in "${!PIDS[@]}"; do
  if wait "${PIDS[$index]}"; then
    say "shard $index finished"
  else
    say "shard $index FAILED (see $RUN/logs/shard-$index.log)"
    FAILED=$(( FAILED + 1 ))
  fi
done
say "$(( SHARDS - FAILED )) of $SHARDS shards finished"

say "aggregating"
"$RUNNER" uv run python scripts/sherlock/aggregate.py \
  --run-dir "$RUN" --draws "${BOOTSTRAP_DRAWS:-2000}" 2>&1 | tee -a "$MAIN"

say "done; results in $RUN/aggregate.json"
exit 0
