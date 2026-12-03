#!/usr/bin/env bash
# Verify the setup in seconds, without loading a model.
#
#   sh_dev -p gpu -G 1 -t 0:30:00
#   ./scripts/sherlock/preflight.sh
#
# Run it on the host, not through run.sh: this script enters the container itself.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"
source "$HERE/config.sh"

FAILED=0
ok()   { printf "  \033[32mok\033[0m    %s\n" "$*"; }
bad()  { printf "  \033[31mFAIL\033[0m  %s\n" "$*"; FAILED=$(( FAILED + 1 )); }
warn() { printf "  \033[33mwarn\033[0m  %s\n" "$*"; }

echo "preflight for $REPO"
echo
echo "paths"
[ -d "$REPO/experiments" ] && ok "repo at $REPO" || bad "no experiments/ under $REPO"
[ -x "$RUNNER" ] && ok "runner $RUNNER" || bad "no runner at $RUNNER"
[ -f "$REPO/data/labels/labels.json" ] && ok "data/labels present" \
  || warn "data/labels missing (only scripts/label_parser.py needs it)"
mkdir -p "$RUN" 2>/dev/null && [ -w "$RUN" ] && ok "output dir writable: $RUN" \
  || bad "cannot write $RUN"

[ "$FAILED" -gt 0 ] && { echo; echo "$FAILED check(s) failed; fix these first"; exit 1; }

echo
echo "container"
if "$RUNNER" uv run python -c "import sys; print(sys.version.split()[0])" >/tmp/.btl_pf 2>&1; then
  ok "python $(cat /tmp/.btl_pf) in the container"
else
  bad "container could not run python:"; sed 's/^/        /' /tmp/.btl_pf; exit 1
fi

"$RUNNER" uv run python - <<'PY'
import importlib.metadata as md
for name in ("vllm", "torch", "transformers", "polars", "scipy", "numpy", "hydra-core"):
    try:
        print(f"  ok    {name} {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"  FAIL  {name} is not installed")
PY

echo
echo "environment reaching the container"
INSIDE=$(VLLM_BATCH_INVARIANT=1 APPTAINERENV_VLLM_BATCH_INVARIANT=1 \
  SINGULARITYENV_VLLM_BATCH_INVARIANT=1 "$RUNNER" uv run python \
  -c "import os; print(os.environ.get('VLLM_BATCH_INVARIANT'))" 2>/dev/null | tr -d '\r\n ')
[ "$INSIDE" = "1" ] && ok "VLLM_BATCH_INVARIANT arrives as 1" \
  || bad "VLLM_BATCH_INVARIANT arrives as '$INSIDE'; check run.sh for --cleanenv"

echo
echo "gpu"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  warn "no nvidia-smi; run this on a GPU node"
else
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/        /'
  COUNT=$("$RUNNER" uv run python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null | tr -d '\r\n ')
  if [ "$COUNT" = "$SHARDS" ]; then
    ok "torch sees $COUNT GPUs, matching SHARDS=$SHARDS"
  elif [ "${COUNT:-0}" -gt 0 ] 2>/dev/null; then
    warn "torch sees $COUNT GPUs but SHARDS=$SHARDS; fine on an interactive node"
  else
    bad "torch sees no GPU (got '$COUNT')"
  fi
fi

echo
echo "model weights"
CACHED=$("$RUNNER" uv run python - <<PY 2>/dev/null
from huggingface_hub import snapshot_download
try:
    print(snapshot_download("$MODEL", local_files_only=True))
except Exception:
    print("")
PY
)
[ -n "$CACHED" ] && ok "$MODEL cached at $CACHED" \
  || warn "$MODEL not cached; the job fetches it once before forking"

echo
echo "quota"
command -v sh_quota >/dev/null 2>&1 && sh_quota 2>/dev/null | sed 's/^/        /' \
  || warn "sh_quota unavailable here"

echo
if [ "$FAILED" -eq 0 ]; then
  echo "all checks passed. Next: ./scripts/sherlock/smoke.sh for an end-to-end run."
else
  echo "$FAILED check(s) failed."
fi
rm -f /tmp/.btl_pf
exit "$FAILED"
