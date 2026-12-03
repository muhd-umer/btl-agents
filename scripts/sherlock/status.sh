#!/usr/bin/env bash
# Progress of a sweep: queue state, per-shard steps, the observed rate, and current results.
#
# The rate is read off the shard logs rather than predicted, so it reflects the hardware the
# job actually landed on.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"
source "$HERE/config.sh"

echo "run $RUN"
[ -f "$RUN/run_config.txt" ] && sed 's/^/  /' "$RUN/run_config.txt"
echo

echo "::: queue :::"
squeue -u "$USER" -o "%.18i %.12P %.14j %.2t %.11M %.6D %R" 2>/dev/null \
  | grep -E "JOBID|btl-" || echo "  nothing queued"
echo

"$RUNNER" uv run python - "$RUN" "$SHARDS" "$TASKS_PER_SHARD" <<'PY'
import json, re, sys
from datetime import datetime
from pathlib import Path

run, shards, per_shard = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
stamp = re.compile(r"^=== (\S+) shard \d+ (START|END|SKIP|begin|done)\s*(\S*)")
task_line = re.compile(r"\]\[btl\.(measure|sample)\]\[INFO\] - task (\d+)")

print("::: shards :::")
print(f"  {'shard':5s} {'sample':7s} {'measure':8s} {'baselines':10s} "
      f"{'done':5s} {'tasks':>7s} {'rate':>11s} {'left':>8s}")
for k in range(shards):
    out, log = run / f"shard-{k}", run / "logs" / f"shard-{k}.log"
    mark = lambda p: "yes" if (out / p).exists() else "-"
    seen, started, rate, remaining = 0, None, "", ""
    if log.exists():
        text = log.read_text(errors="replace")
        seen = len({int(m.group(2)) for m in task_line.finditer(text)})
        for line in text.splitlines():
            hit = stamp.match(line)
            if hit and hit.group(2) == "START" and hit.group(3) == "measure":
                started = datetime.fromisoformat(hit.group(1))
        if started is not None and seen > 0:
            elapsed = (datetime.now(started.tzinfo) - started).total_seconds()
            per = elapsed / seen
            rate = f"{per / 60:.1f} min/task"
            if not (out / "measure" / "likelihoods.parquet").exists():
                remaining = f"{per * (per_shard - seen) / 3600:.1f} h"
    print(f"  {k:<5d} {mark('sample/draws.parquet'):7s} "
          f"{mark('measure/likelihoods.parquet'):8s} "
          f"{mark('baselines/decisions.parquet'):10s} "
          f"{mark('SHARD_COMPLETE'):5s} {seen:>3d}/{per_shard:<3d} {rate:>11s} {remaining:>8s}")

summary = run / "aggregate.json"
if not summary.exists():
    print("\nno aggregate.json yet")
    raise SystemExit(0)

data = json.loads(summary.read_text())
print(f"\n::: aggregate: {data['tasks']} tasks over {data['shards']} shards :::")
for key in ("raw_form_gain", "calibrated_form_gain",
            "raw_pragmatic_gain", "calibrated_pragmatic_gain"):
    band = data["intervals"].get(key)
    if band:
        print(f"  {key:28s} {band['mean']:+.3f} [{band['lo']:+.3f}, {band['hi']:+.3f}]")
for name, block in (data.get("baselines") or {}).items():
    print(f"  {name:32s} {block['accuracy']:.3f} "
          f"[{block['lo']:.3f}, {block['hi']:.3f}]  n={block['decisions']}")
PY
