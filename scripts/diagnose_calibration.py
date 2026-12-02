from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btl.metrics.information import (
    NATS_PER_BIT,
    entropy_vs_log_loss,
    is_scale_invariant,
    is_temperature_scalable,
    loto_temperature_scale,
    posterior_probabilities,
    priors_match,
    ranking_metrics,
    recovered_information,
    reliability_diagram,
)
from btl.reporting import fmt

console = Console()


def load_log_priors(tasks_path: Path) -> dict[int, np.ndarray]:
    """Read uniform log priors per task directly from tasks.json."""
    raw = json.loads(tasks_path.read_text())
    priors = {}
    for index, entry in enumerate(raw):
        size = len(entry["hypotheses"])
        priors[index] = np.full(size, -np.log(size), dtype=float)
    return priors


def calibration_stats(
    log_scores: np.ndarray, truth: np.ndarray, log_prior: np.ndarray, bins: int = 10
) -> dict[str, float]:
    """Entropy, log loss, overconfidence gap, and ECE on surviving samples."""
    rows = np.arange(len(truth))
    alive = np.isfinite(log_scores[rows, truth])
    if not alive.any():
        return {
            "entropy": float("nan"),
            "log_loss": float("nan"),
            "gap": float("nan"),
            "ece": float("nan"),
        }
    scores, y = log_scores[alive], truth[alive]
    entropy, log_loss = entropy_vs_log_loss(scores, y, log_prior)
    posterior = posterior_probabilities(scores, log_prior)
    outcomes = np.zeros_like(posterior, dtype=bool)
    outcomes[np.arange(len(y)), y] = True
    ece = reliability_diagram(posterior.ravel(), outcomes.ravel(), bins=bins)["ece"]
    return {
        "entropy": entropy,
        "log_loss": log_loss,
        "gap": log_loss - entropy,
        "ece": float(ece),
    }


def summarize_block(
    name: str,
    task_ids: np.ndarray,
    log_scores: np.ndarray,
    truth: np.ndarray,
    log_prior: np.ndarray,
) -> dict:
    try:
        raw_info = recovered_information(log_scores, truth, log_prior)
        raw_bits, ruled_out = raw_info.bits, raw_info.ruled_out
    except ZeroDivisionError:
        raw_bits, ruled_out = None, 1.0
    raw_cal = calibration_stats(log_scores, truth, log_prior)
    ranks = ranking_metrics(log_scores, truth)

    record = {
        "name": name,
        "n": int(len(truth)),
        "raw_bits": raw_bits,
        "ruled_out": ruled_out,
        "raw_entropy": raw_cal["entropy"],
        "raw_log_loss": raw_cal["log_loss"],
        "raw_gap": raw_cal["gap"],
        "raw_ece": raw_cal["ece"],
        "beta_mean": None,
        "beta_min": None,
        "beta_max": None,
        "cal_bits": None,
        "cal_delta": None,
        "cal_gap": None,
        "cal_ece": None,
        **ranks,
    }

    if is_scale_invariant(log_scores):
        record.update(
            {
                "cal_bits": raw_bits,
                "cal_delta": None if raw_bits is None else 0.0,
                "cal_gap": raw_cal["gap"],
                "cal_ece": raw_cal["ece"],
            }
        )
    elif is_temperature_scalable(log_scores):
        scaled, per_task_beta = loto_temperature_scale(
            log_scores, truth, log_prior, task_ids
        )
        betas = list(per_task_beta.values())
        cal_info = recovered_information(scaled, truth, log_prior)
        cal_cal = calibration_stats(scaled, truth, log_prior)
        record.update(
            {
                "beta_mean": float(np.mean(betas)),
                "beta_min": float(np.min(betas)),
                "beta_max": float(np.max(betas)),
                "cal_bits": cal_info.bits,
                "cal_delta": (None if raw_bits is None else cal_info.bits - raw_bits),
                "cal_gap": cal_cal["gap"],
                "cal_ece": cal_cal["ece"],
            }
        )
    return record


def render_table(title: str, records: list[dict], max_bits: float) -> None:
    table = Table(title=f"{title}  (prior entropy = {max_bits:.3f} bits)")
    table.add_column("Model / Condition", style="bold")
    table.add_column("n", justify="right")
    table.add_column("Raw G(q)", justify="right")
    table.add_column("H(q)", justify="right")
    table.add_column("LogLoss", justify="right")
    table.add_column("Gap", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("LOTO β", justify="right")
    table.add_column("Cal G(qβ)", justify="right", style="cyan")
    table.add_column("Δ Cal", justify="right")
    table.add_column("Cal Gap", justify="right")
    table.add_column("Top-1", justify="right")
    table.add_column("Top-5", justify="right")
    table.add_column("Med/Mean Rank", justify="right")

    for r in records:
        beta_str = (
            "—"
            if r["beta_mean"] is None
            else f"{r['beta_mean']:.3f} [{r['beta_min']:.2f},{r['beta_max']:.2f}]"
        )
        raw_str = "—" if r["raw_bits"] is None else f"{r['raw_bits']:+.3f}"
        if r["ruled_out"] > 0:
            raw_str += f" ({r['ruled_out']:.0%} out)"
        table.add_row(
            r["name"],
            str(r["n"]),
            raw_str,
            fmt(r["raw_entropy"]),
            fmt(r["raw_log_loss"]),
            fmt(r["raw_gap"], "+.3f"),
            fmt(r["raw_ece"], ".4f"),
            beta_str,
            fmt(r["cal_bits"], "+.3f"),
            fmt(r["cal_delta"], "+.3f"),
            fmt(r["cal_gap"], "+.3f"),
            f"{r['top1']:.1%}",
            f"{r['top5']:.1%}",
            f"{r['median_rank']:.1f} / {r['mean_rank']:.2f}",
        )
    console.print(table)


def audit_measure(
    path: Path, priors: dict[int, np.ndarray], per_task: bool = False
) -> dict[str, dict]:
    df = pl.read_parquet(path)
    prior_list = list(priors.values())
    if not priors_match(prior_list):
        raise ValueError(
            "tasks disagree on |H|; pooled LOTO calibration assumes equal |H|"
        )
    log_prior = prior_list[0]

    receivers = df["receiver"].unique(maintain_order=True).to_list()
    records = []
    by_name = {}
    for name in receivers:
        sub = df.filter(pl.col("receiver") == name)
        task_ids = sub["task"].to_numpy()
        truth = sub["hypothesis"].to_numpy()
        ll = np.array(sub["log_likelihoods"].to_list(), dtype=float)
        rec = summarize_block(name, task_ids, ll, truth, log_prior)
        records.append(rec)
        by_name[name] = rec

    max_bits = float(-log_prior[0] / NATS_PER_BIT)
    render_table("Measure: Receiver Calibration & Ranking", records, max_bits)

    if {"exact_decoder", "pragmatic_literal"} <= by_name.keys():
        exact_raw = by_name["exact_decoder"]["raw_bits"]
        exact_cal = by_name["exact_decoder"]["cal_bits"]
        prag_raw = by_name["pragmatic_literal"]["raw_bits"]
        prag_cal = by_name["pragmatic_literal"]["cal_bits"]
        naive_raw = (
            by_name["naive_literal"]["raw_bits"] if "naive_literal" in by_name else None
        )
        raw_form = (
            None if exact_raw is None or prag_raw is None else exact_raw - prag_raw
        )
        exact_raw_vs_prag_cal = (
            None if exact_raw is None or prag_cal is None else exact_raw - prag_cal
        )
        both_cal_form = (
            None if exact_cal is None or prag_cal is None else exact_cal - prag_cal
        )
        delta_prag = (
            None if prag_cal is None or prag_raw is None else prag_cal - prag_raw
        )
        console.print(
            f"[bold]Implied pooled form_gain:[/bold] "
            f"raw = {fmt(raw_form, '+.3f')} bits  |  "
            f"exact_raw - prag_cal = {fmt(exact_raw_vs_prag_cal, '+.3f')} bits  |  "
            f"exact_cal - prag_cal = {fmt(both_cal_form, '+.3f')} bits  "
            f"(Δ pragmatic = {fmt(delta_prag, '+.3f')} bits; naive = {fmt(naive_raw, '.3f')} bits)\n"
        )

    if per_task:
        for name in receivers:
            sub = df.filter(pl.col("receiver") == name)
            task_ids = sub["task"].to_numpy()
            truth = sub["hypothesis"].to_numpy()
            ll = np.array(sub["log_likelihoods"].to_list(), dtype=float)
            scaled, betas = (
                loto_temperature_scale(ll, truth, log_prior, task_ids)
                if is_temperature_scalable(ll)
                else (None, {})
            )
            t_table = Table(title=f"Per-task breakdown: {name}")
            t_table.add_column("Task", justify="right")
            t_table.add_column("Raw G(q)", justify="right")
            t_table.add_column("Gap", justify="right")
            t_table.add_column("Held-out β", justify="right")
            t_table.add_column("Cal G(qβ)", justify="right", style="cyan")
            t_table.add_column("Top-1", justify="right")
            t_table.add_column("Mean Rank", justify="right")
            for task in sorted(set(int(t) for t in task_ids)):
                mask = task_ids == task
                try:
                    task_raw_bits = recovered_information(
                        ll[mask], truth[mask], log_prior
                    ).bits
                except ZeroDivisionError:
                    task_raw_bits = None
                cal = calibration_stats(ll[mask], truth[mask], log_prior)
                rk = ranking_metrics(ll[mask], truth[mask])
                cal_bits = (
                    recovered_information(scaled[mask], truth[mask], log_prior).bits
                    if scaled is not None
                    else None
                )
                beta = betas.get(task)
                t_table.add_row(
                    str(task),
                    fmt(task_raw_bits, "+.3f"),
                    fmt(cal["gap"], "+.3f"),
                    fmt(beta, ".3f"),
                    fmt(cal_bits, "+.3f"),
                    f"{rk['top1']:.1%}",
                    f"{rk['mean_rank']:.2f}",
                )
            console.print(t_table)
    return by_name


def audit_paraphrase(path: Path, priors: dict[int, np.ndarray]) -> None:
    df = pl.read_parquet(path)
    prior_list = list(priors.values())
    if not priors_match(prior_list):
        raise ValueError(
            "tasks disagree on |H|; pooled LOTO calibration assumes equal |H|"
        )
    log_prior = prior_list[0]
    max_bits = float(-log_prior[0] / NATS_PER_BIT)
    conditions = [
        ("original", "original_log_likelihoods"),
        ("fluent", "fluent_log_likelihoods"),
        ("flat", "flat_log_likelihoods"),
    ]

    for subset_label, frame in (
        ("kept == True (literal-preserving)", df.filter(pl.col("kept"))),
        ("all messages (unfiltered)", df),
    ):
        if frame.height == 0:
            console.print(
                f"[yellow]skipping Paraphrase ({subset_label}): 0 messages[/yellow]"
            )
            continue
        task_ids = frame["task"].to_numpy()
        truth = frame["hypothesis"].to_numpy()
        records = []
        by_name = {}
        for label, col in conditions:
            if col not in frame.columns:
                continue
            ll = np.array(frame[col].to_list(), dtype=float)
            rec = summarize_block(label, task_ids, ll, truth, log_prior)
            records.append(rec)
            by_name[label] = rec

        render_table(f"Paraphrase ({subset_label})", records, max_bits)
        if {"original", "fluent", "flat"} <= by_name.keys():
            flu_raw, flat_raw = (
                by_name["fluent"]["raw_bits"],
                by_name["flat"]["raw_bits"],
            )
            orig_cal = by_name["original"]["cal_bits"]
            flu_cal, flat_cal = (
                by_name["fluent"]["cal_bits"],
                by_name["flat"]["cal_bits"],
            )
            raw_gap = (
                None if flu_raw is None or flat_raw is None else flu_raw - flat_raw
            )
            cal_gap = (
                None if flu_cal is None or flat_cal is None else flu_cal - flat_cal
            )
            orig_flu = (
                None if orig_cal is None or flu_cal is None else orig_cal - flu_cal
            )
            orig_flat = (
                None if orig_cal is None or flat_cal is None else orig_cal - flat_cal
            )
            console.print(
                f"[bold]Paraphrase deltas ({subset_label}):[/bold] "
                f"raw (fluent - flat) = {fmt(raw_gap, '+.3f')} bits  |  "
                f"calibrated (fluent - flat) = {fmt(cal_gap, '+.3f')} bits  |  "
                f"calibrated (orig - fluent) = {fmt(orig_flu, '+.3f')} bits  |  "
                f"calibrated (orig - flat) = {fmt(orig_flat, '+.3f')} bits\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only calibration and ranking audit of saved likelihoods and paraphrases."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/qwen3-4b-main"),
        help="Run directory containing sample/, measure/, and/or paraphrase/.",
    )
    parser.add_argument(
        "--per-task",
        action="store_true",
        help="Also print per-task calibration tables for each receiver.",
    )
    args = parser.parse_args()

    tasks_path = args.run_dir / "sample" / "tasks.json"
    if not tasks_path.exists():
        raise FileNotFoundError(f"missing {tasks_path}")
    priors = load_log_priors(tasks_path)

    measure_path = args.run_dir / "measure" / "likelihoods.parquet"
    if measure_path.exists():
        audit_measure(measure_path, priors, per_task=args.per_task)
    else:
        console.print(f"[yellow]skipping measure audit (no {measure_path})[/yellow]")

    paraphrase_path = args.run_dir / "paraphrase" / "paraphrase.parquet"
    if paraphrase_path.exists():
        audit_paraphrase(paraphrase_path, priors)
    else:
        console.print(
            f"[yellow]skipping paraphrase audit (no {paraphrase_path})[/yellow]"
        )


if __name__ == "__main__":
    main()
