# Reading Between the Lines in LLM Agent Teams

TODO.

## Layout

```
btl/
  types.py            Task, Generation, Draw, Utterance
  seeding.py          per-sample seeds hashed from (task, experiment, index)
  records.py          parquet and json io for draws, tasks, results
  reporting.py        console formatting shared by the analysis scripts
  env/                scenes, task generation, prompts, dialogue rollouts
  lm/backend.py       vllm wrapper: batch-invariant scoring and generation
  receivers/          the three observation models
    parse/            LiteralParser: field scores, margin calibration, parses
  inference/          beliefs over briefings, Bayes-optimal option, team metrics
  metrics/            G(q), tilt calibration, ranking metrics, token costs
  baselines.py        end-to-end LLM decision baselines, no Bayes head
  paraphrase.py       form controls
  controls.py         replay and batch-invariance checks
conf/                 hydra config; conf/experiment/ selects an arm
experiments/          sample, controls, measure, paraphrase, baselines
scripts/              environment check, labelling, offline audits
tests/cpu             pure-function tests
tests/gpu             replay, scoring and batch invariance; needs cuda
```

## Setup

Needs Python 3.12+, a CUDA GPU, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/check_deps.py
```

`check_deps.py` reports the GPU, the vllm build and the measured batch-invariance noise floor.

**Note:** Set `VLLM_BATCH_INVARIANT=1` for every run because without it, scores drift across batch compositions by more than the effects being measured.

## Usage

Generation and scoring are separate, so every metric can be recomputed offline from saved
draws. Each stage writes its own directory under one run name, which is the layout the
analysis scripts expect:

```
outputs/<run>/sample/      # draws.parquet, tasks.json
outputs/<run>/controls/
outputs/<run>/measure/     # likelihoods, decisions, summary, metadata
outputs/<run>/paraphrase/
```

```bash
export VLLM_BATCH_INVARIANT=1
RUN=outputs/qwen3-4b-v1

# 1. sample dialogues and estimator draws
uv run python -m experiments.sample \
  engine.model=Qwen/Qwen3-4B hydra.run.dir=$RUN/sample

# 2. verify the decoder
uv run python -m experiments.controls \
  draws_dir=$RUN/sample hydra.run.dir=$RUN/controls

# 3. score every receiver: bits, decisions and team metrics
uv run python -m experiments.measure \
  draws_dir=$RUN/sample engine.model=Qwen/Qwen3-4B \
  pragmatic.fit_draws_dir=outputs/fit_draws/qwen3-4b hydra.run.dir=$RUN/measure
```

Optional runs, all reading the same draws:

```bash
uv run python -m experiments.paraphrase draws_dir=$RUN/sample hydra.run.dir=$RUN/paraphrase
uv run python -m experiments.baselines  draws_dir=$RUN/sample hydra.run.dir=$RUN/baselines
```

`experiments.baselines` decides by prompting an agent directly, with no Bayes head, which
anchors the information numbers to end-to-end task accuracy.

Message length is capped through the prompt, so a budget sweep needs its own draws per arm:

```bash
for b in 5 10 20 50; do
  uv run python -m experiments.sample  dialogue.budget=$b hydra.run.dir=$RUN/draws-$b
  uv run python -m experiments.measure dialogue.budget=$b draws_dir=$RUN/draws-$b \
    pragmatic.fit_draws_dir=$RUN/fit-$b hydra.run.dir=$RUN/measure-$b
done
```

`pragmatic.fit_draws_dir` persists the per-hypothesis draws the pragmatic receiver fits on.
Point it somewhere stable: those draws dominate the runtime and are reusable across scoring
runs sharing a sender, length cap and seed.

### Offline analysis

TODO: describe the analysis scripts. For now, they are:

```bash
uv run python scripts/diagnose_calibration.py      --run-dir $RUN
uv run python scripts/analyze_unmentioned_facts.py --run-dir $RUN
```

### Labelling

`scripts/label_parser.py` hand-labels messages and scores the parser against them. Nothing is fitted on these labels; they are held out, and the rate at which a labelled message states a fact outside its own briefing is the measured truth behind the calibration's fitted `rate_out`.

### Modal

To run using Modal, `modal_app.py` script is provided. As an example, to run the measure experiment with Qwen3-4B model, you can use the following command:

```bash
modal run modal_app.py --cmd measure --run-name qwen3-4b-v1 --args "engine.model=Qwen/Qwen3-4B"
```
