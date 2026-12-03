from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btl.metrics.information import (
    NATS_PER_BIT,
    beta_unidentified,
    is_scale_invariant,
    is_temperature_scalable,
    loto_temperature_scale,
    priors_match,
)
from btl.reporting import fmt

RECEIVERS = ("naive_literal", "pragmatic_literal", "exact_decoder")


def per_sample_bits(
    log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The per-sample terms whose mean over survivors is G(q).

    Keeping the terms rather than their mean is what lets the bootstrap resample tasks
    without rescoring anything

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        true_index: (S,) index of the hypothesis each sample was drawn from
        log_prior: (|H|,) log p(h)

    Returns:
        Per-sample bits and a mask of the samples that did not rule the truth out
    """
    rows = np.arange(len(true_index))
    truth = log_scores[rows, true_index]
    marginal = logsumexp(log_prior[None, :] + log_scores, axis=1)
    alive = np.isfinite(truth)
    with np.errstate(invalid="ignore"):
        terms = np.where(alive, (truth - marginal) / NATS_PER_BIT, 0.0)
    return terms, alive


def task_totals(
    terms: np.ndarray, alive: np.ndarray, groups: np.ndarray, tasks: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse per-sample terms to one (sum, count) per task, in `tasks` order.

    Args:
        terms: (S,) per-sample bits
        alive: (S,) which samples survived
        groups: (S,) task id per sample
        tasks: the task ids to report, in order

    Returns:
        Summed bits and surviving-sample counts, both (len(tasks),)
    """
    sums = np.zeros(len(tasks))
    counts = np.zeros(len(tasks))
    index = {task: position for position, task in enumerate(tasks)}
    for task in tasks:
        mask = (groups == task) & alive
        sums[index[task]] = terms[mask].sum()
        counts[index[task]] = mask.sum()
    return sums, counts


def pooled(sums: np.ndarray, counts: np.ndarray) -> float | None:
    total = counts.sum()
    return None if total == 0 else float(sums.sum() / total)


def load_shards(run_dir: Path) -> dict:
    """Read every finished shard and give its tasks globally unique ids.

    Args:
        run_dir: directory holding shard-*/ subdirectories

    Returns:
        Concatenated likelihood rows, baseline decisions, per-task summaries and the prior

    Raises:
        FileNotFoundError: if no shard has a measure output
        ValueError: if the shards disagree on the hypothesis count
    """
    shards = sorted(
        (d for d in run_dir.glob("shard-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[1]),
    )
    likelihoods, decisions, summaries, priors, seen = [], [], [], [], []
    rates: list[dict] = []
    for shard in shards:
        measure = shard / "measure" / "likelihoods.parquet"
        tasks_path = shard / "sample" / "tasks.json"
        if not measure.exists() or not tasks_path.exists():
            print(f"  skipping {shard.name}: no measure output yet")
            continue
        index = int(shard.name.split("-")[1])
        offset = index * 100_000

        entries = json.loads(tasks_path.read_text())
        for local, entry in enumerate(entries):
            size = len(entry["hypotheses"])
            priors.append(np.full(size, -np.log(size), dtype=float))
            seen.append(offset + local)

        frame = pl.read_parquet(measure).with_columns(
            (pl.col("task") + offset).alias("task")
        )
        likelihoods.append(frame.with_columns(pl.lit(index).alias("shard")))

        summary = shard / "measure" / "summary.parquet"
        if summary.exists():
            summaries.append(
                pl.read_parquet(summary).with_columns(
                    (pl.col("task") + offset).alias("task"),
                    pl.lit(index).alias("shard"),
                )
            )
        meta = shard / "measure" / "metadata.json"
        if meta.exists():
            rates.extend(
                json.loads(meta.read_text()).get("margin_calibration", {}).values()
            )

        decision = shard / "baselines" / "decisions.parquet"
        if decision.exists():
            decisions.append(
                pl.read_parquet(decision).with_columns(
                    (pl.col("task") + offset).alias("task"),
                    pl.lit(index).alias("shard"),
                )
            )

    if not likelihoods:
        raise FileNotFoundError(f"no shard under {run_dir} has a measure output")
    if not priors_match(priors):
        raise ValueError(
            "shards disagree on |H|; a pooled calibration assumes one hypothesis count"
        )
    return {
        "likelihoods": pl.concat(likelihoods, how="vertical_relaxed"),
        "summaries": (
            pl.concat(summaries, how="vertical_relaxed") if summaries else None
        ),
        "decisions": (
            pl.concat(decisions, how="vertical_relaxed") if decisions else None
        ),
        "log_prior": priors[0],
        "tasks": np.array(sorted(seen)),
        "shards": len(likelihoods),
        "margin_rates": rates,
    }


def pooled_margin_rates(rates: list[dict]) -> dict | None:
    """Mention rates over every task, fitted and read straight off the parser's sign.

    Args:
        rates: one per-task margin_calibration block from each shard's metadata

    Returns:
        Pooled means and the identified-fact count, or None when no shard recorded any

    Raises:
        KeyError: if a shard was measured before the parser rates were recorded
    """
    if not rates:
        return None
    missing = [key for key in ("argmax_in", "argmax_out") if key not in rates[0]]
    if missing:
        raise KeyError(
            f"a shard's margin_calibration has no {missing}; it was measured by an older "
            "experiments/measure.py. Re-run measure for that shard, or drop it from the "
            "run directory"
        )
    live = [
        (rate_in, rate_out)
        for entry in rates
        for rate_in, rate_out, dead in zip(
            entry["rate_in"], entry["rate_out"], entry["unidentified"]
        )
        if not dead
    ]
    facts = sum(len(entry["slope"]) for entry in rates)
    argmax_in = [value for entry in rates for value in entry["argmax_in"]]
    argmax_out = [value for entry in rates for value in entry["argmax_out"]]
    return {
        "tasks": len(rates),
        "facts": facts,
        "identified_facts": len(live),
        "fitted_rate_in": float(np.mean([r for r, _ in live])) if live else None,
        "fitted_rate_out": float(np.mean([r for _, r in live])) if live else None,
        "argmax_rate_in": float(np.mean(argmax_in)),
        "argmax_rate_out": float(np.mean(argmax_out)),
    }


def calibrate(
    frame: pl.DataFrame, tasks: np.ndarray, log_prior: np.ndarray
) -> dict[str, dict]:
    """Score every receiver over all tasks at once, raw and tilt-calibrated.

    The per-shard runs each calibrated over their own handful of tasks. Refitting over the
    pooled set is the point of the sweep: more held-out folds, and a separable training fold
    stops being likely

    Args:
        frame: concatenated likelihood rows with globally unique task ids
        tasks: every task id, in order
        log_prior: (|H|,) log p(h)

    Returns:
        One entry per receiver, each carrying the per-task sums the bootstrap resamples
    """
    out: dict[str, dict] = {}
    for name in frame["receiver"].unique(maintain_order=True).to_list():
        sub = frame.filter(pl.col("receiver") == name).sort("task", "sample")
        scores = np.array(sub["log_likelihoods"].to_list(), dtype=float)
        truth = sub["hypothesis"].to_numpy()
        groups = sub["task"].to_numpy()

        raw_terms, raw_alive = per_sample_bits(scores, truth, log_prior)
        raw_sums, raw_counts = task_totals(raw_terms, raw_alive, groups, tasks)
        entry = {
            "samples": int(len(truth)),
            "raw_bits": pooled(raw_sums, raw_counts),
            "ruled_out": float(1.0 - raw_alive.mean()),
            "raw_sums": raw_sums,
            "raw_counts": raw_counts,
            "scale_invariant": bool(is_scale_invariant(scores)),
            "beta_unidentified": 0,
            "pinned_tasks": [],
        }
        if entry["scale_invariant"]:
            # a hard 0/-inf model is its own tilt, so the calibrated estimate is the raw one
            entry["cal_sums"], entry["cal_counts"] = raw_sums, raw_counts
            entry["calibrated_bits"] = entry["raw_bits"]
        elif is_temperature_scalable(scores):
            scaled, per_task_beta = loto_temperature_scale(
                scores, truth, log_prior, groups
            )
            cal_terms, cal_alive = per_sample_bits(scaled, truth, log_prior)
            cal_sums, cal_counts = task_totals(cal_terms, cal_alive, groups, tasks)
            pinned = [t for t, b in per_task_beta.items() if beta_unidentified(b)]
            entry.update(
                {
                    "cal_sums": cal_sums,
                    "cal_counts": cal_counts,
                    "calibrated_bits": pooled(cal_sums, cal_counts),
                    "beta_mean": float(np.mean(list(per_task_beta.values()))),
                    "beta_min": float(np.min(list(per_task_beta.values()))),
                    "beta_max": float(np.max(list(per_task_beta.values()))),
                    "beta_unidentified": len(pinned),
                    "pinned_tasks": sorted(int(t) for t in pinned),
                }
            )
        else:
            entry["cal_sums"] = entry["cal_counts"] = None
            entry["calibrated_bits"] = None
        out[name] = entry
    return out


def identified_only(
    entries: dict[str, dict], tasks: np.ndarray
) -> dict[str, float | None]:
    """Pooled bits and gains over the tasks whose tilt is identified in every receiver.

    A gain is a difference, so a task dropped from one receiver has to be dropped from all
    of them; mixing an identified figure for one with an all-fold figure for another
    compares two different task sets

    Args:
        entries: per-receiver output of `calibrate`
        tasks: every task id, in order

    Returns:
        Per-receiver bits and the two gains, all over the common identified tasks
    """
    pinned = {task for entry in entries.values() for task in entry["pinned_tasks"]}
    keep = ~np.isin(tasks, sorted(pinned))
    out: dict[str, float | None] = {"tasks": int(keep.sum()), "dropped": sorted(pinned)}
    if not keep.any():
        return out
    bits: dict[str, float | None] = {}
    for name, entry in entries.items():
        if entry.get("cal_sums") is None:
            bits[name] = None
            continue
        bits[name] = pooled(entry["cal_sums"][keep], entry["cal_counts"][keep])
        out[f"calibrated_bits_{name}"] = bits[name]

    def difference(left: str, right: str) -> float | None:
        a, b = bits.get(left), bits.get(right)
        return None if a is None or b is None else a - b

    out["calibrated_form_gain"] = difference("exact_decoder", "pragmatic_literal")
    out["calibrated_pragmatic_gain"] = difference("pragmatic_literal", "naive_literal")
    return out


def bootstrap_bits(
    entries: dict[str, dict], tasks: np.ndarray, draws: int, seed: int
) -> dict:
    """Percentile intervals for the bits and the gains, resampling whole tasks.

    The task is the independent unit: samples inside one share a task instance, so
    resampling samples would understate the spread. Each receiver is resampled on the same
    task draw, which is what keeps a difference of two receivers a paired quantity

    Args:
        entries: per-receiver output of `calibrate`
        tasks: every task id, in order
        draws: bootstrap replicates
        seed: generator seed

    Returns:
        Intervals keyed by quantity, each with mean, lo and hi
    """
    rng = np.random.default_rng(seed)
    n = len(tasks)
    picks = rng.integers(0, n, size=(draws, n))

    def replicate(kind: str, name: str) -> np.ndarray | None:
        entry = entries.get(name)
        if entry is None or entry.get(f"{kind}_sums") is None:
            return None
        sums = entry[f"{kind}_sums"][picks].sum(axis=1)
        counts = entry[f"{kind}_counts"][picks].sum(axis=1)
        return np.where(counts > 0, sums / np.where(counts > 0, counts, 1.0), np.nan)

    series: dict[str, np.ndarray] = {}
    for name in RECEIVERS:
        for kind, label in (("raw", "raw"), ("cal", "calibrated")):
            values = replicate(kind, name)
            if values is not None:
                series[f"{label}_bits_{name}"] = values
    for kind, label in (("raw", "raw"), ("cal", "calibrated")):
        exact, prag, naive = (replicate(kind, r) for r in RECEIVERS[::-1])
        if exact is not None and prag is not None:
            series[f"{label}_form_gain"] = exact - prag
        if prag is not None and naive is not None:
            series[f"{label}_pragmatic_gain"] = prag - naive

    return {
        key: {
            "mean": float(np.nanmean(values)),
            "lo": float(np.nanpercentile(values, 2.5)),
            "hi": float(np.nanpercentile(values, 97.5)),
        }
        for key, values in series.items()
    }


def bootstrap_baselines(frame: pl.DataFrame, draws: int, seed: int) -> dict:
    """Accuracy per baseline with an interval that respects the clustering by task.

    direct_llm_team contributes one decision per agent off a single transcript, so those
    decisions are not independent. Resampling tasks rather than decisions is what stops the
    interval coming out too narrow

    Args:
        frame: concatenated baseline decision rows
        draws: bootstrap replicates
        seed: generator seed

    Returns:
        Per-baseline decision count, accuracy and percentile interval
    """
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for name in frame["baseline"].unique(maintain_order=True).to_list():
        sub = frame.filter(pl.col("baseline") == name)
        tasks = np.array(sorted(set(sub["task"].to_list())))
        by_task = {
            task: sub.filter(pl.col("task") == task)["correct"].to_numpy().astype(float)
            for task in tasks
        }
        hits = np.array([by_task[t].sum() for t in tasks])
        totals = np.array([len(by_task[t]) for t in tasks])
        picks = rng.integers(0, len(tasks), size=(draws, len(tasks)))
        replicates = hits[picks].sum(axis=1) / totals[picks].sum(axis=1)
        out[name] = {
            "tasks": int(len(tasks)),
            "decisions": int(totals.sum()),
            "accuracy": float(hits.sum() / totals.sum()),
            "lo": float(np.percentile(replicates, 2.5)),
            "hi": float(np.percentile(replicates, 97.5)),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="pool every shard of a scaled run and attach bootstrap intervals"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    print(f"reading shards under {args.run_dir}")
    data = load_shards(args.run_dir)
    tasks, log_prior = data["tasks"], data["log_prior"]
    ceiling = float(-log_prior[0] / NATS_PER_BIT)
    print(
        f"{data['shards']} shards, {len(tasks)} tasks, "
        f"{data['likelihoods'].height} likelihood rows, ceiling {ceiling:.3f} bits"
    )

    entries = calibrate(data["likelihoods"], tasks, log_prior)
    intervals = bootstrap_bits(entries, tasks, args.draws, args.seed)

    print(f"\nreceivers, 95% percentile intervals over {args.draws} task resamples")
    print(f"  {'receiver':18s} {'raw bits':>24s} {'calibrated bits':>24s}  beta")
    for name in RECEIVERS:
        entry = entries.get(name)
        if entry is None:
            continue
        raw = intervals.get(f"raw_bits_{name}")
        cal = intervals.get(f"calibrated_bits_{name}")
        beta = (
            "identity (scale invariant)"
            if entry["scale_invariant"]
            else fmt(entry.get("beta_mean"), ".3f", "n/a")
        )
        print(
            f"  {name:18s} "
            f"{fmt(entry['raw_bits'], '+.3f', 'n/a'):>8s} "
            f"[{fmt(raw and raw['lo'], '+.3f', 'n/a')}, {fmt(raw and raw['hi'], '+.3f', 'n/a')}] "
            f"{fmt(entry['calibrated_bits'], '+.3f', 'n/a'):>8s} "
            f"[{fmt(cal and cal['lo'], '+.3f', 'n/a')}, {fmt(cal and cal['hi'], '+.3f', 'n/a')}]  "
            f"{beta}"
        )
        if entry["beta_unidentified"]:
            print(
                f"      {entry['beta_unidentified']} of {len(tasks)} folds sat on the "
                f"search bound: tasks {entry['pinned_tasks'][:8]}"
            )

    print("\ngains")
    for key in (
        "raw_pragmatic_gain",
        "calibrated_pragmatic_gain",
        "raw_form_gain",
        "calibrated_form_gain",
    ):
        band = intervals.get(key)
        if band is None:
            continue
        excludes = "yes" if band["lo"] > 0.0 else "no"
        print(
            f"  {key:28s} {band['mean']:+.3f} "
            f"[{band['lo']:+.3f}, {band['hi']:+.3f}]  above zero: {excludes}"
        )

    pinned_any = {t for e in entries.values() for t in e["pinned_tasks"]}
    if pinned_any:
        restricted = identified_only(entries, tasks)
        print(
            f"\nover the {restricted['tasks']} of {len(tasks)} tasks identified for every "
            f"receiver (dropping {len(pinned_any)} whose tilt sat on the bound)"
        )
        for key in ("calibrated_form_gain", "calibrated_pragmatic_gain"):
            print(f"  {key:28s} {fmt(restricted.get(key), '+.3f', 'n/a')}")
    else:
        restricted = None

    margin = pooled_margin_rates(data["margin_rates"])
    if margin is not None:
        print(
            f"\nmargin map over {margin['tasks']} tasks, "
            f"{margin['identified_facts']} of {margin['facts']} facts identified"
        )
        print(
            f"  fitted        in {fmt(margin['fitted_rate_in'], '.3f', 'n/a')}  "
            f"out {fmt(margin['fitted_rate_out'], '.4f', 'n/a')}"
        )
        print(
            f"  parser argmax in {margin['argmax_rate_in']:.3f}  "
            f"out {margin['argmax_rate_out']:.4f}   (no labelling, scales with the run)"
        )

    baselines = None
    if data["decisions"] is not None:
        baselines = bootstrap_baselines(data["decisions"], args.draws, args.seed)
        print("\nbaselines, interval clustered by task")
        print(f"  {'baseline':32s} {'tasks':>6s} {'decisions':>10s} {'accuracy':>23s}")
        for name, block in baselines.items():
            print(
                f"  {name:32s} {block['tasks']:6d} {block['decisions']:10d} "
                f"{block['accuracy']:8.3f} [{block['lo']:.3f}, {block['hi']:.3f}]"
            )
    else:
        print("\nno baseline decisions found under any shard")

    destination = args.out or (args.run_dir / "aggregate.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "run_dir": str(args.run_dir),
                "shards": data["shards"],
                "tasks": len(tasks),
                "ceiling_bits": ceiling,
                "bootstrap_draws": args.draws,
                "receivers": {
                    name: {
                        key: value
                        for key, value in entry.items()
                        if not isinstance(value, np.ndarray)
                    }
                    for name, entry in entries.items()
                },
                "intervals": intervals,
                "identified_only": restricted,
                "margin_rates": margin,
                "baselines": baselines,
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
