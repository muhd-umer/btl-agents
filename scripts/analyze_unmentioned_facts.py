from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btl.metrics.information import (
    is_temperature_scalable,
    loto_temperature_scale,
    posterior_probabilities,
    priors_match,
)
from btl.receivers.base import fact_matrix
from btl.receivers.parse.base import private_facts
from btl.records import load_tasks
from btl.reporting import fmt

console = Console()

IMPACT_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("irrelevant (0)", 0.0, 0.0),
    ("mild (0-2)", 0.0, 2.0),
    ("strong (2-5)", 2.0, 5.0),
    ("disqualifying (5+)", 5.0, float("inf")),
)

CSV_COLUMNS: tuple[str, ...] = (
    "receiver",
    "calibrated",
    "bucket",
    "valid_samples",
    "n_pairs",
    "n_true",
    "n_false",
    "base_rate",
    "mean_p_true",
    "mean_p_false",
    "separation",
    "auroc",
    "brier",
    "brier_skill",
    "binary_bits",
    "zero_prob_errors",
)


def impact_bucket(max_abs_effect: float) -> str:
    """Bucket a fact by its maximum absolute effect on any option."""
    if max_abs_effect == 0.0:
        return "irrelevant (0)"
    if max_abs_effect < 2.0:
        return "mild (0-2)"
    if max_abs_effect < 5.0:
        return "strong (2-5)"
    return "disqualifying (5+)"


def reconstruct_stated_facts(
    naive_log_scores: np.ndarray, fact_inc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Recover exact LiteralParser stated-fact flags from naive_literal's finite support.

    For naive_literal, hypothesis h is consistent iff it contains every stated fact. On any
    non-degenerate row, intersecting all consistent hypotheses recovers the exact stated-fact
    bitmask (provided every non-stated fact can be omitted from at least one consistent h).

    Args:
        naive_log_scores: (S, |H|) log-likelihoods from naive_literal
        fact_inc: (|H|, |P|) boolean incidence matrix for private facts

    Returns:
        stated: (S, |P|) boolean matrix (all False on degenerate rows)
        valid: (S,) boolean mask, True where naive_literal had >= 1 consistent hypothesis
    """
    if naive_log_scores.ndim != 2 or fact_inc.ndim != 2:
        raise ValueError("naive_log_scores and fact_inc must be 2D arrays")
    if naive_log_scores.shape[1] != fact_inc.shape[0]:
        raise ValueError(
            f"hypothesis count mismatch: {naive_log_scores.shape[1]} vs {fact_inc.shape[0]}"
        )
    finite = naive_log_scores[np.isfinite(naive_log_scores)]
    if finite.size and not np.allclose(finite, finite[0]):
        raise ValueError(
            "naive_literal scores vary across surviving hypotheses, so they are not the 0/-inf "
            "support this reconstruction reads; it would silently return no stated facts"
        )
    n_samples = naive_log_scores.shape[0]
    n_priv = fact_inc.shape[1]
    stated = np.zeros((n_samples, n_priv), dtype=bool)
    valid = np.zeros(n_samples, dtype=bool)
    for row in range(n_samples):
        consistent = np.isfinite(naive_log_scores[row])
        if consistent.any():
            valid[row] = True
            stated[row] = fact_inc[consistent].all(axis=0)
    return stated, valid


# marginals that are equal in exact arithmetic come out of the matrix product differing in
# the last bit, and ranking those apart turns numerical dust into apparent signal. A receiver
# that cannot separate unmentioned facts at all has to score 0.5, so scores are snapped to a
# resolution far below anything a probability here means before they are ranked
AUROC_DECIMALS = 12

MIN_BASELINE_PAIRS = 20


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact rank-based AUROC with average tie handling.

    Args:
        labels: (N,) whether each pair is a positive
        scores: (N,) predicted probability per pair

    Returns:
        The area, or None when either class is empty
    """
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(np.round(s, AUROC_DECIMALS))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def conditional_fact_baseline(
    labels: np.ndarray, facts: np.ndarray, fallback: np.ndarray
) -> np.ndarray:
    """Per-fact rate at which a speaker held a fact its message did not state.

    Args:
        labels: (N,) whether the speaker held each evaluated fact
        facts: (N,) which fact each pair refers to
        fallback: (N,) prior used where a fact has too few pairs to estimate from

    Returns:
        An (N,) baseline aligned with labels
    """
    baseline = np.asarray(fallback, dtype=float).copy()
    for fact in np.unique(facts):
        rows = facts == fact
        if rows.sum() >= MIN_BASELINE_PAIRS:
            baseline[rows] = float(labels[rows].mean())
    return baseline


def summarize_unmentioned_pairs(
    labels: np.ndarray,
    probs: np.ndarray,
    prior_probs: np.ndarray,
    *,
    receiver: str,
    calibrated: bool,
    bucket: str,
    valid_samples: int,
) -> dict:
    """Compute fact-level recovery metrics over a set of unmentioned (sample, fact) pairs."""
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(probs, dtype=float)
    p0 = np.asarray(prior_probs, dtype=float)
    n_pairs = int(y.size)
    n_true = int(y.sum())
    n_false = n_pairs - n_true
    if n_pairs == 0:
        return {
            "receiver": receiver,
            "calibrated": calibrated,
            "bucket": bucket,
            "valid_samples": valid_samples,
            "n_pairs": 0,
            "n_true": 0,
            "n_false": 0,
            "base_rate": None,
            "mean_p_true": None,
            "mean_p_false": None,
            "separation": None,
            "auroc": None,
            "brier": None,
            "brier_skill": None,
            "binary_bits": None,
            "zero_prob_errors": 0,
        }

    base_rate = float(y.mean())
    mean_p_true = float(p[y].mean()) if n_true > 0 else None
    mean_p_false = float(p[~y].mean()) if n_false > 0 else None
    separation = (
        None
        if mean_p_true is None or mean_p_false is None
        else mean_p_true - mean_p_false
    )
    auroc = compute_auroc(y, p)
    yf = y.astype(float)
    brier = float(np.mean((p - yf) ** 2))
    prior_brier = float(np.mean((p0 - yf) ** 2))
    brier_skill = float(1.0 - brier / prior_brier) if prior_brier > 0.0 else None

    p_assigned = np.where(y, p, 1.0 - p)
    p0_assigned = np.where(y, p0, 1.0 - p0)
    zero_prob_mask = p_assigned <= 0.0
    zero_prob_errors = int(zero_prob_mask.sum())
    alive = ~zero_prob_mask & (p0_assigned > 0.0)
    if alive.any():
        binary_bits = float(
            np.mean(np.log2(p_assigned[alive]) - np.log2(p0_assigned[alive]))
        )
    else:
        binary_bits = None

    return {
        "receiver": receiver,
        "calibrated": calibrated,
        "bucket": bucket,
        "valid_samples": valid_samples,
        "n_pairs": n_pairs,
        "n_true": n_true,
        "n_false": n_false,
        "base_rate": base_rate,
        "mean_p_true": mean_p_true,
        "mean_p_false": mean_p_false,
        "separation": separation,
        "auroc": auroc,
        "brier": brier,
        "brier_skill": brier_skill,
        "binary_bits": binary_bits,
        "zero_prob_errors": zero_prob_errors,
    }


def _resolve_tasks_path(run_dir: Path) -> Path:
    local = run_dir / "sample" / "tasks.json"
    if local.exists():
        return local
    meta_path = run_dir / "measure" / "metadata.json"
    if meta_path.exists():
        draws_dir = json.loads(meta_path.read_text()).get("draws_dir")
        if isinstance(draws_dir, str) and draws_dir:
            candidate = Path(draws_dir) / "tasks.json"
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        f"Could not locate sample/tasks.json for {run_dir}; check measure/metadata.json draws_dir"
    )


def _resolve_naive_likelihoods_path(
    run_dir: Path, naive_run_dir: Path | None
) -> Path | None:
    if naive_run_dir is not None:
        candidate = naive_run_dir / "measure" / "likelihoods.parquet"
        if not candidate.exists():
            raise FileNotFoundError(f"Missing {candidate}")
        return candidate
    local = run_dir / "measure" / "likelihoods.parquet"
    if local.exists():
        df = pl.read_parquet(local, columns=["receiver"])
        if (df["receiver"] == "naive_literal").any():
            return local
    meta_path = run_dir / "measure" / "metadata.json"
    if meta_path.exists():
        draws_dir = json.loads(meta_path.read_text()).get("draws_dir")
        if isinstance(draws_dir, str) and draws_dir:
            sibling = Path(draws_dir).parent / "measure" / "likelihoods.parquet"
            if sibling.exists():
                df = pl.read_parquet(sibling, columns=["receiver"])
                if (df["receiver"] == "naive_literal").any():
                    return sibling
    return None


def analyze_run(
    run_dir: Path,
    *,
    naive_run_dir: Path | None = None,
    include_calibrated: bool = True,
) -> dict:
    """Run offline unmentioned-fact recovery analysis on a completed measure directory."""
    tasks = load_tasks(_resolve_tasks_path(run_dir))
    likelihoods_path = run_dir / "measure" / "likelihoods.parquet"
    if not likelihoods_path.exists():
        raise FileNotFoundError(f"Missing {likelihoods_path}")

    naive_path = _resolve_naive_likelihoods_path(run_dir, naive_run_dir)
    if naive_path is None:
        raise FileNotFoundError(
            f"Could not find naive_literal likelihoods for {run_dir}; pass --naive-run-dir"
        )

    ll_df = pl.read_parquet(likelihoods_path)
    naive_df = pl.read_parquet(naive_path).filter(pl.col("receiver") == "naive_literal")
    if naive_df.height == 0:
        raise ValueError(f"No naive_literal rows found in {naive_path}")

    fact_inc_by_task: dict[int, np.ndarray] = {}
    prior_fact_by_task: dict[int, np.ndarray] = {}
    buckets_by_task: dict[int, list[str]] = {}
    for t_idx, task in enumerate(tasks):
        inc = fact_matrix(task)
        fact_inc_by_task[t_idx] = inc
        prior_h = np.exp(task.log_prior)
        prior_fact_by_task[t_idx] = prior_h @ inc.astype(float)
        priv = private_facts(task)
        buckets_by_task[t_idx] = [
            impact_bucket(float(np.max(np.abs(task.facts[f].effects)))) for f in priv
        ]

    # map (task, sample) -> (stated_mask, valid, true_hypothesis) from naive_literal.
    stated_lookup: dict[tuple[int, int], tuple[np.ndarray, bool]] = {}
    for t_idx in sorted(naive_df["task"].unique().to_list()):
        sub = naive_df.filter(pl.col("task") == t_idx).sort("sample")
        scores = np.array(sub["log_likelihoods"].to_list(), dtype=float)
        stated, valid = reconstruct_stated_facts(scores, fact_inc_by_task[int(t_idx)])
        for sample_id, mask, ok in zip(sub["sample"].to_list(), stated, valid):
            stated_lookup[(int(t_idx), int(sample_id))] = (mask, bool(ok))

    same_prior = priors_match([t.log_prior for t in tasks])
    receivers = ll_df["receiver"].unique(maintain_order=True).to_list()

    overall_rows: list[dict] = []
    bucket_rows: list[dict] = []

    for name in receivers:
        sub = ll_df.filter(pl.col("receiver") == name).sort(["task", "sample"])
        task_ids = sub["task"].to_numpy()
        sample_ids = sub["sample"].to_numpy()
        truth = sub["hypothesis"].to_numpy()
        raw_scores = np.array(sub["log_likelihoods"].to_list(), dtype=float)

        variants: list[tuple[bool, np.ndarray]] = [(False, raw_scores)]
        if include_calibrated and same_prior and is_temperature_scalable(raw_scores):
            scaled, _ = loto_temperature_scale(
                raw_scores, truth, tasks[0].log_prior, task_ids
            )
            variants.append((True, scaled))

        for is_cal, scores in variants:
            all_labels: list[bool] = []
            all_probs: list[float] = []
            all_priors: list[float] = []
            all_buckets: list[str] = []
            all_facts: list[int] = []
            valid_samples = 0

            for row_idx in range(len(truth)):
                t_idx = int(task_ids[row_idx])
                s_idx = int(sample_ids[row_idx])
                key = (t_idx, s_idx)
                if key not in stated_lookup:
                    continue
                stated_mask, naive_valid = stated_lookup[key]
                if not naive_valid:
                    continue

                task = tasks[t_idx]
                q_h = posterior_probabilities(
                    scores[row_idx : row_idx + 1], task.log_prior
                )[0]
                if float(q_h.sum()) <= 0.0:
                    continue

                valid_samples += 1
                inc = fact_inc_by_task[t_idx]
                true_mask = inc[int(truth[row_idx])]
                fact_probs = q_h @ inc.astype(float)
                p0_vec = prior_fact_by_task[t_idx]
                f_buckets = buckets_by_task[t_idx]

                for f_idx in range(len(stated_mask)):
                    if stated_mask[f_idx]:
                        continue
                    all_facts.append(f_idx)
                    all_labels.append(bool(true_mask[f_idx]))
                    all_probs.append(float(fact_probs[f_idx]))
                    all_priors.append(float(p0_vec[f_idx]))
                    all_buckets.append(f_buckets[f_idx])

            labels_arr = np.array(all_labels, dtype=bool)
            probs_arr = np.array(all_probs, dtype=float)
            priors_arr = np.array(all_priors, dtype=float)
            # score against p(X_f | f not stated), not the unconditional p(X_f). Staying
            # silent about a fact is itself evidence against holding it, so the
            # unconditional prior credits a receiver for the selection effect of having
            # conditioned on non-mention, which on this task family is worth a factor of
            # two or more
            priors_arr = conditional_fact_baseline(
                np.array(all_labels, dtype=bool),
                np.array(all_facts, dtype=int),
                priors_arr,
            )
            buckets_arr = np.array(all_buckets, dtype=object)

            overall_rows.append(
                summarize_unmentioned_pairs(
                    labels_arr,
                    probs_arr,
                    priors_arr,
                    receiver=name,
                    calibrated=is_cal,
                    bucket="all",
                    valid_samples=valid_samples,
                )
            )
            for b_name, _, _ in IMPACT_BUCKETS:
                mask = buckets_arr == b_name
                if not mask.any():
                    continue
                bucket_rows.append(
                    summarize_unmentioned_pairs(
                        labels_arr[mask],
                        probs_arr[mask],
                        priors_arr[mask],
                        receiver=name,
                        calibrated=is_cal,
                        bucket=b_name,
                        valid_samples=valid_samples,
                    )
                )

    return {
        "run_dir": str(run_dir),
        "naive_likelihoods": str(naive_path),
        "overall": overall_rows,
        "by_impact": bucket_rows,
    }


def render_tables(result: dict) -> None:
    overall_table = Table(
        title=f"Unmentioned Private Fact Recovery ({Path(result['run_dir']).name})"
    )
    overall_table.add_column("Receiver", style="bold")
    overall_table.add_column("Samples", justify="right")
    overall_table.add_column("Pairs (T/F)", justify="right")
    overall_table.add_column("Base", justify="right")
    overall_table.add_column("P(f|true)", justify="right", style="green")
    overall_table.add_column("P(f|false)", justify="right")
    overall_table.add_column("Lift", justify="right", style="cyan")
    overall_table.add_column("AUROC", justify="right", style="cyan")
    overall_table.add_column("Brier", justify="right")
    overall_table.add_column("Skill", justify="right")
    overall_table.add_column("Bits/fact", justify="right")
    overall_table.add_column("0-prob err", justify="right")

    for r in result["overall"]:
        label = f"{r['receiver']} (cal)" if r["calibrated"] else r["receiver"]
        overall_table.add_row(
            label,
            str(r["valid_samples"]),
            f"{r['n_pairs']} ({r['n_true']}/{r['n_false']})",
            fmt(r["base_rate"], ".3f"),
            fmt(r["mean_p_true"], ".3f"),
            fmt(r["mean_p_false"], ".3f"),
            fmt(r["separation"], "+.3f"),
            fmt(r["auroc"], ".3f"),
            fmt(r["brier"], ".4f"),
            fmt(r["brier_skill"], "+.3f"),
            fmt(r["binary_bits"], "+.3f"),
            str(r["zero_prob_errors"]),
        )
    console.print(overall_table)

    if result["by_impact"]:
        impact_table = Table(
            title="Unmentioned Fact Recovery by Decision Weight (|effect|)"
        )
        impact_table.add_column("Receiver", style="bold")
        impact_table.add_column("Impact Bucket")
        impact_table.add_column("Pairs (T/F)", justify="right")
        impact_table.add_column("P(f|true)", justify="right", style="green")
        impact_table.add_column("P(f|false)", justify="right")
        impact_table.add_column("Lift", justify="right", style="cyan")
        impact_table.add_column("AUROC", justify="right", style="cyan")
        impact_table.add_column("Brier Skill", justify="right")
        impact_table.add_column("Bits/fact", justify="right")

        for r in result["by_impact"]:
            label = f"{r['receiver']} (cal)" if r["calibrated"] else r["receiver"]
            impact_table.add_row(
                label,
                r["bucket"],
                f"{r['n_pairs']} ({r['n_true']}/{r['n_false']})",
                fmt(r["mean_p_true"], ".3f"),
                fmt(r["mean_p_false"], ".3f"),
                fmt(r["separation"], "+.3f"),
                fmt(r["auroc"], ".3f"),
                fmt(r["brier_skill"], "+.3f"),
                fmt(r["binary_bits"], "+.3f"),
            )
        console.print(impact_table)


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in CSV_COLUMNS})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline analysis of posterior recovery on unmentioned private facts "
            "using saved measure/likelihoods.parquet and sample/tasks.json."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/qwen3-4b-main-v2"),
        help="Run directory containing measure/likelihoods.parquet.",
    )
    parser.add_argument(
        "--naive-run-dir",
        type=Path,
        default=None,
        help=(
            "Optional run directory providing naive_literal likelihoods "
            "(auto-detected from draws_dir for mismatch runs if omitted)."
        ),
    )
    parser.add_argument(
        "--no-calibrated",
        action="store_true",
        help="Skip LOTO temperature-calibrated variants.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to save overall + impact-bucket rows as CSV.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to save the full JSON result.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = analyze_run(
        args.run_dir,
        naive_run_dir=args.naive_run_dir,
        include_calibrated=not args.no_calibrated,
    )
    render_tables(result)
    if args.csv is not None:
        write_csv(args.csv, [*result["overall"], *result["by_impact"]])
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
