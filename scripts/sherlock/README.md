# Scaled runs on Sherlock

Shard a run across the node's 8 H100s and pool the shards with bootstrap intervals. Task
count is the point: `single_agent_full_disclosure` yields one decision per task and
`direct_llm_team` three, so how tightly any end-to-end accuracy can be stated is set by how
many tasks the run covers. `sizing.py` turns a task count into the interval it buys.

## How the sharding works, and why

`experiments/sample.py` draws its tasks from one rng advanced in order, so there is no way
to ask it for tasks 25–49 without generating 0–24 first. **Shards are therefore split by
seed**, not by task index: shard *k* runs with `seed = SEED_BASE + k` and generates its own
`TASKS_PER_SHARD` tasks. Those are independent draws from the same generator, so their union
is a valid sample of `SHARDS × TASKS_PER_SHARD` tasks. No code change is needed.

Each shard also needs its own `pragmatic.fit_draws_dir`: `validate_fit_draws` stamps the seed
into `conditions.json` and refuses a store written under different conditions.

Each shard calibrates over its own tasks, which is **not** the figure to report. `aggregate.py`
refits the tilt over the pooled task set — more held-out folds, and a training fold that is
perfectly separable, which pins β at the search bound, stops being likely.

## Files

| File              | Purpose                                                        |
| ----------------- | -------------------------------------------------------------- |
| `config.sh`       | Every setting; sourced by the rest. Override from the environment |
| `sizing.py`       | What interval a task count buys. No runtime estimate            |
| `smoke.sh`        | Toy end-to-end run on one GPU, to validate the pipeline         |
| `submit.sh`       | Submits the job                                                 |
| `sweep.sbatch`    | One node, 8 GPUs: forks a shard onto each, then aggregates      |
| `shard.sh`        | One shard: sample → measure → baselines. Also runs standalone   |
| `aggregate.py`    | Pools the shards, refits the tilt, bootstraps           |
| `stopping.sbatch` | The SPEAK/STOP sweep: one shard of tasks per GPU                |
| `stopping_pool.py`| Pools the stopping shards into one accuracy-tokens curve |
| `status.sh`       | Queue state, per-shard progress, current results                |

## Use

Run these **on the host, not through `run.sh`**. Each script enters the container itself;
wrapping one in `run.sh` would nest Apptainer inside an image that has no `apptainer`
binary, and fail with `command not found`.

```bash
cd /home/groups/cioffi/mumer/btl-agents

# 1. see what a given size buys; nothing is submitted
.sherlock_env/run.sh uv run python scripts/sherlock/sizing.py --table --separate 0.75 1.00

# 2. validate the pipeline at toy size on a GPU node (a few minutes)
sh_dev -p gpu -G 1 -t 1:00:00
./scripts/sherlock/smoke.sh

# 3. submit
./scripts/sherlock/submit.sh                    # or DRY_RUN=1 first
TASKS_PER_SHARD=32 ./scripts/sherlock/submit.sh # bigger

# 4. watch
./scripts/sherlock/status.sh

# 5. results; the job already wrote these itself when the shards finished
.sherlock_env/run.sh uv run python scripts/sherlock/aggregate.py --run-dir outputs/scale-v1
```

`submit.sh` records the configuration and the git sha in `$RUN/run_config.txt`.

## How many tasks

`sizing.py` answers this exactly, with no hardware in it. Pass `--separate P Q` for two
accuracies you want to tell apart:

```
per shard  tasks  full-disc n  half-width    0.75 vs 1.00
        4     32           32       14.4pp       separable
       13    104          104        8.2pp       separable
       25    200          200        6.0pp       separable
       32    256          256        5.3pp       separable
```

Shards run side by side, so the job's wall clock is one shard's work, not the sum.

## How long it takes

Measured, not predicted. The only timing on record is this project's own 5090 run
(`outputs/recalibrated.log`: **1900 s/task** for the uncapped arm at `pragmatic.samples=32`,
and 83, 118, 491, 1424 s/task for the 5, 10, 20 and 50 word arms). An H100 will differ, by a
factor nobody here has measured, so the scripts do not pretend to know it.

Instead `status.sh` reports the rate the job is actually achieving and projects what is left:

```
  shard sample  measure  baselines  done    tasks        rate     left
  0     yes     -        -          -      3/25   14.2 min/task    5.2 h
```

Start with `TASKS_PER_SHARD=13`, read the real rate off the first shard within the hour, then
decide whether to go bigger. Cost is roughly linear in both tasks and `pragmatic.samples`,
because the fit draws dominate.

If a shard does hit the walltime mid-`measure`, the sender fit draws are already cached to
disk per task, so a resubmit regenerates nothing and only rescores.

## Resuming

Every step is skipped when its output already exists, so a shard that dies partway can be
resubmitted alone:

```bash
sh_dev -p gpu -G 1 -t 8:00:00
./scripts/sherlock/shard.sh 3
.sherlock_env/run.sh uv run python scripts/sherlock/aggregate.py --run-dir outputs/scale-v1
```

The job aggregates whatever finished, so one dead shard does not block pooling the rest. If
the job hits its walltime before aggregating, run `aggregate.py` by hand; it needs no GPU.

## What `aggregate.py` reports

- Raw and calibrated bits per receiver, with 95% percentile intervals.
- Pragmatic and form gains, with intervals, and whether each excludes zero.
- Baseline accuracy per baseline, with an interval **clustered by task**: `direct_llm_team`
  contributes one decision per agent off a single transcript, so those decisions are not
  independent and resampling decisions would report an interval that is too narrow.
- A count of folds whose tilt sat on the search bound, and which tasks they were. When any
  fold pins, the gains are also reported over the tasks identified for every receiver,
  since a gain is a difference and a task dropped from one side has to be dropped from both.
- Mention rates over every task, fitted beside the parser's own argmax, and how many facts
  carried enough signal to identify.

The bootstrap resamples whole tasks, since the task is the independent unit. It reuses each
task's out-of-fold β rather than refitting inside the loop, so the leave-one-task-out
structure is preserved and 2000 replicates cost seconds.

## SPEAK/STOP sweep

`stopping.sbatch` reuses the tasks a measurement run already generated, so a shard here is
a slice of tasks rather than a seed. Point it at a finished run and it puts shard *k*'s
tasks on GPU *k*:

```bash
SCALE_RUN=$PWD/outputs/scale-v1 STOP_TASKS=5 sbatch \
  --export ALL,REPO=$PWD scripts/sherlock/stopping.sbatch
```

`STOP_TASKS` is per shard, so 5 over 8 shards is 40 tasks. It skips a shard that already
has a `stopping.parquet`, so a partial run resumes. Shards run concurrently, so walltime
is one shard's: a task costs about 13 min at `STOP_LOOKAHEAD=2` and 3 min at 1, which is
why the script asks for two hours rather than twelve. Raise `--time` with `STOP_TASKS`,
and keep it tight otherwise — shorter jobs start sooner. Pooling needs no GPU:

```bash
.sherlock_env/run.sh uv run python scripts/sherlock/stopping_pool.py \
  --run-dir outputs/stopping-v1
```

`STOP_LOOKAHEAD` is the lever that matters. At 1 the rule prices a message on its own,
which in a hidden profile is near zero for the opening move, so the team can deadlock and
never speak. At 2 it prices the message against the same round completed without it,
which is the marginal contribution and is large exactly when the agent is needed. The
pooled table reports `rule R` against `always R`, the reward of simply saying everything,
so a rule that buys nothing is visible rather than implied.

## Labels

Nothing in the sweep reads `data/labels/`; only `scripts/label_parser.py` does, and it is a
separate manual analysis. Scaling tasks needs no new labels, because labels measure the
*parser* — a prompt and a model — not the tasks the messages came from, and more tasks from
the same scene produce messages of the same style.

Each run now reports the quantity worth checking a fitted rate against, with no labelling at
all: `parser argmax in … out …` beside the fitted pair. Membership is known by construction,
so that measurement costs nothing and sharpens with the draw count.

Fresh labels are needed when the message distribution changes: a new scene, a different
sender model, or a different length cap. Labels are keyed by `(task, kind, index)` into one
draws directory, so they can only be scored against the draws they were taken from.

## Notes

- The job pins one shard per GPU with `CUDA_VISIBLE_DEVICES`, staggers their starts by 20 s
  so eight model loads do not hit host memory together, splits `--cpus-per-task` across them
  via `OMP_NUM_THREADS`, and fetches the weights once up front so eight cold downloads cannot
  race on the cache.
- `scripts/sherlock/aggregate.py` needs no GPU and no container; it reads saved parquet. It
  runs anywhere the repo and its venv do, including your local box.
- `controls.py` runs on shard 0 only: it verifies the decoder, which does not vary by shard.
- Set `BUDGET` to a word cap to scale one arm of the budget sweep instead of the uncapped arm.
  The capped arms are much cheaper per task: 83, 118, 491 and 1424 s against 1900 for
  uncapped, on the 5090 those numbers came from.
- Check `sh_quota` first. Each shard writes its own fit-draw store, roughly 1 MB per task.
- Each H100 has 80 GB, so GPU memory is not a constraint for a 4 B model (~8 GB of weights).
  `GPU_MEM_UTIL=0.85` is safe with one engine per card and leaves a generous KV cache; the
  binding constraint is compute, not memory.
