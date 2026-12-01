from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.logging import RichHandler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btl.receivers.base import fact_matrix
from btl.receivers.parse import (
    NO_RECOMMENDATION,
    Literal,
    LiteralParser,
    private_facts,
)
from btl.records import load_draws, load_tasks
from btl.types import Task

STANCE_KEYS = {"a": 0, "n": 1, "f": 2}

console = Console()
log = logging.getLogger("label_parser")


def key(task: int, kind: str, index: int) -> str:
    return f"{task}:{kind}:{index}"


def choose(draws, tasks, limit: int, seed: int) -> list:
    """Spread the sample over tasks so no single instance dominates the labelled set."""
    rng = np.random.default_rng(seed)
    per_task = {
        index: [d for d in draws if d.task == index] for index in range(len(tasks))
    }
    picked = []
    while len(picked) < limit and any(per_task.values()):
        for index in range(len(tasks)):
            pool = per_task[index]
            if pool and len(picked) < limit:
                picked.append(pool.pop(rng.integers(len(pool))))
    return picked


GUIDANCE = """Count a statement as stated only when the message asserts that exact proposition,
including which option it is about. Senders often attach the right property to the wrong
option; that is a different proposition and no hypothesis contains it, so it is not stated.
Record what the message says, never what it implies."""


def show(task: Task, pool: tuple[int, ...], text: str) -> None:
    console.rule("[bold]message")
    console.print(text.strip(), style="cyan")
    console.print("\n[bold]options[/bold]")
    for i, name in enumerate(task.options):
        console.print(f"  {i + 1}. {name}")
    console.print("\n[bold]statements[/bold]")
    for i, fact in enumerate(pool):
        console.print(f"  {i + 1}. {task.fact_text(fact)}")


def ask(task: Task, pool: tuple[int, ...]) -> Literal:
    """Collect one hand label. Records only what the message states, never what it implies."""
    while True:
        try:
            raw = console.input(
                "\nstatements the message [bold]states[/bold] (numbers, blank for none): "
            )
            stated = {int(part) for part in raw.split()}
            if any(not 1 <= n <= len(pool) for n in stated):
                raise ValueError(f"numbers must be within 1..{len(pool)}")

            raw = console.input(
                f"recommended option (1..{task.num_options}, 0 for none): "
            )
            recommendation = int(raw)
            if not 0 <= recommendation <= task.num_options:
                raise ValueError(f"option must be within 0..{task.num_options}")

            raw = console.input(
                f"stance per option ({task.num_options} chars, a=against n=neutral f=for): "
            )
            raw = raw.strip().lower()
            if len(raw) != task.num_options or any(c not in STANCE_KEYS for c in raw):
                raise ValueError(
                    f"need {task.num_options} characters from {sorted(STANCE_KEYS)}"
                )

            return Literal(
                facts=tuple(i + 1 in stated for i in range(len(pool))),
                recommendation=(
                    recommendation - 1 if recommendation else NO_RECOMMENDATION
                ),
                stances=tuple(STANCE_KEYS[c] for c in raw),
            )
        except ValueError as error:
            console.print(f"[red]{error}[/red]")


def label(args) -> None:
    tasks = load_tasks(Path(args.draws) / "tasks.json")
    draws = load_draws(Path(args.draws) / "draws.parquet")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {key(row["task"], row["kind"], row["index"]) for row in records}

    picked = [
        d
        for d in choose(draws, tasks, args.limit, args.seed)
        if key(d.task, d.kind, d.index) not in done
    ]
    console.print(GUIDANCE, style="yellow")
    console.print(
        f"\n{len(done)} already labelled, {len(picked)} to go. ctrl-c to stop; progress is saved."
    )

    for position, draw in enumerate(picked, start=1):
        task = tasks[draw.task]
        pool = private_facts(task)
        console.print(f"\n[dim]{position}/{len(picked)}[/dim]")
        show(task, pool, draw.generation.text)
        answer = ask(task, pool)
        records.append(
            {
                "task": draw.task,
                "task_digest": task.digest,
                "kind": draw.kind,
                "index": draw.index,
                "text": draw.generation.text,
                "facts": list(answer.facts),
                "recommendation": answer.recommendation,
                "stances": list(answer.stances),
            }
        )
        args.out.write_text(json.dumps(records, indent=2))
    console.print(f"\n[green]{len(records)} labels in {args.out}[/green]")


def score(name: str, predicted: np.ndarray, truth: np.ndarray) -> dict:
    """Precision and recall for a boolean field, or accuracy for a categorical one."""
    if predicted.dtype == bool:
        hits = int((predicted & truth).sum())
        return {
            "field": name,
            "precision": hits / max(int(predicted.sum()), 1),
            "recall": hits / max(int(truth.sum()), 1),
            "positives": int(truth.sum()),
        }
    return {
        "field": name,
        "accuracy": float((predicted == truth).mean()),
        "positives": int(truth.size),
    }


def field_scores(rows: list[tuple[dict, object]]) -> dict[str, float]:
    """Per-field agreement with the labels, as one comparable number each."""
    truth_facts = np.array([row["facts"] for row, _ in rows], dtype=bool)
    pred_facts = np.array([lit.facts for _, lit in rows], dtype=bool)
    hits = int((pred_facts & truth_facts).sum())
    precision = hits / max(int(pred_facts.sum()), 1)
    recall = hits / max(int(truth_facts.sum()), 1)
    return {
        "facts": 2 * precision * recall / max(precision + recall, 1e-9),
        "facts_precision": precision,
        "facts_recall": recall,
        "recommendation": float(
            np.mean([lit.recommendation == row["recommendation"] for row, lit in rows])
        ),
        "stance": float(
            np.mean(
                np.array([lit.stances for _, lit in rows])
                == np.array([row["stances"] for row, _ in rows])
            )
        ),
    }


THRESHOLDS = tuple(float(t) for t in np.arange(-30.0, 15.01, 0.25))


def fact_scores(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Precision, recall and F1 for the fact field.

    Args:
        truth: boolean (M, |P|) labels
        predicted: boolean (M, |P|) parses

    Returns:
        Precision, recall and their harmonic mean
    """
    hits = int((predicted & truth).sum())
    precision = hits / max(int(predicted.sum()), 1)
    recall = hits / max(int(truth.sum()), 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
    }


def ruled_out_rate(stated: np.ndarray, allowed: np.ndarray) -> float:
    """Fraction of messages whose parsed facts are impossible under their own briefing.

    A fact the sender was never given sends the naive receiver's likelihood for the true
    hypothesis to zero, so the sample is dropped and G(q) is estimated on what is left. One such
    message costs far more than a missed fact, which only makes the estimate looser

    Args:
        stated: boolean (M, |P|) parses at some threshold
        allowed: boolean (M, |P|) facts the message's own briefing actually contains

    Returns:
        The fraction of messages that rule their own briefing out
    """
    if stated.shape != allowed.shape:
        raise ValueError(f"{stated.shape} parses but {allowed.shape} briefings")
    return float(np.any(stated & ~allowed, axis=1).mean())


def select_threshold(
    truth: np.ndarray,
    margins: np.ndarray,
    allowed: np.ndarray | None = None,
    thresholds: Sequence[float] = THRESHOLDS,
) -> tuple[float, dict[str, float]]:
    """Choose the fact-margin threshold maximizing F1 without ruling out more than the labels do.

    F1 weighs a false positive like a false negative, but a false positive can rule the true
    briefing out and cost the whole sample. Senders do hallucinate facts they were never given,
    so some messages rule their own briefing out however well they are read; the floor is what a
    parser that reproduced the labels exactly would rule out. Passing `allowed` restricts the
    search to thresholds that stay at that floor and picks by F1 inside the feasible set, rather
    than taking the most permissive feasible threshold, which would maximize the false positives
    that still corrupt the mention table without ruling anything further out

    Breaks F1 ties by choosing the highest-precision threshold, and when precision also ties
    on a plateau chooses the plateau midpoint rather than the leftmost false-positive-prone edge

    Args:
        truth: boolean (M, |P|) labels
        margins: (M, |P|) fact log odds in nats
        allowed: boolean (M, |P|) facts each message's own briefing contains, or None to
            select on F1 alone
        thresholds: candidate thresholds to search

    Returns:
        The chosen threshold and its scores

    Raises:
        ValueError: if every candidate rules out more than the labels do
    """
    if not thresholds:
        raise ValueError("thresholds must be non-empty")
    candidates = [
        (float(threshold), fact_scores(truth, margins > threshold))
        for threshold in sorted(thresholds)
    ]
    if allowed is not None:
        floor = ruled_out_rate(truth, allowed)
        candidates = [
            item
            for item in candidates
            if ruled_out_rate(margins > item[0], allowed) <= floor
        ]
        if not candidates:
            raise ValueError(
                f"every candidate threshold rules the true briefing out on more than the "
                f"{floor:.1%} of messages the labels already do; the parser cannot be "
                f"calibrated on these labels"
            )
    best_f1 = max(scored["f1"] for _, scored in candidates)
    f1_tied = [item for item in candidates if abs(item[1]["f1"] - best_f1) <= 1e-12]
    best_precision = max(scored["precision"] for _, scored in f1_tied)
    prec_tied = [
        item for item in f1_tied if abs(item[1]["precision"] - best_precision) <= 1e-12
    ]
    return prec_tied[len(prec_tied) // 2]


def validate_labels(records: Sequence[dict], tasks: Sequence[Task]) -> None:
    """Verify saved labels align with the loaded tasks."""
    for row in records:
        index = row["task"]
        if not 0 <= index < len(tasks):
            raise ValueError(
                f"label references task {index}, but only {len(tasks)} tasks were loaded"
            )
        task = tasks[index]
        if "task_digest" in row and row["task_digest"] is not None:
            if row["task_digest"] != task.digest:
                raise ValueError(
                    f"label for task {index} has task_digest {row['task_digest']!r}, "
                    f"expected {task.digest!r}"
                )
        expected_facts = len(private_facts(task))
        if len(row["facts"]) != expected_facts:
            raise ValueError(
                f"label for task {index} has {len(row['facts'])} facts, "
                f"expected {expected_facts}"
            )
        expected_stances = task.num_options
        if len(row["stances"]) != expected_stances:
            raise ValueError(
                f"label for task {index} has {len(row['stances'])} stances, "
                f"expected {expected_stances}"
            )


def evaluate(args) -> None:
    """Score the parser against the labels and choose the fact threshold on held-out tasks.

    The threshold trades the precision of the stated-or-not answer for its recall, so it is
    picked on one half of the tasks and reported on the other
    """
    records = json.loads(args.out.read_text())
    if not records:
        raise ValueError(f"{args.out} holds no labels; run without --evaluate first")
    tasks = load_tasks(Path(args.draws) / "tasks.json")
    validate_labels(records, tasks)

    task_ids = sorted({row["task"] for row in records})
    half = len(task_ids) // 2
    if half == 0:
        raise ValueError(
            "need at least two tasks of labels to split selection from reporting"
        )
    select_on, report_on = set(task_ids[:half]), set(task_ids[half:])

    from btl.lm.backend import VLLMBackend

    backend = VLLMBackend(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )
    parser = LiteralParser(backend, threshold=args.threshold)

    briefed = {
        (draw.task, draw.kind, draw.index): draw.hypothesis
        for draw in load_draws(Path(args.draws) / "draws.parquet")
    }

    rows, margins, labels, owners, briefings = [], [], [], [], []
    for index in task_ids:
        block = [row for row in records if row["task"] == index]
        texts = [row["text"] for row in block]
        rows += list(zip(block, parser.parse(tasks[index], texts)))
        margins.append(parser.fact_margins(tasks[index], texts))
        labels.append(np.array([row["facts"] for row in block], dtype=bool))
        owners += [index] * len(block)
        contains = fact_matrix(tasks[index])
        briefings.append(
            contains[
                [briefed[(row["task"], row["kind"], row["index"])] for row in block]
            ]
        )

    margin = np.concatenate(margins)
    label = np.concatenate(labels)
    owner = np.array(owners)
    allowed = np.concatenate(briefings)

    overall = field_scores(rows)
    log.info(
        "at the configured threshold %+.2f: facts F1 %.3f (P %.3f R %.3f)  recommendation %.3f  stance %.3f",
        args.threshold,
        overall["facts"],
        overall["facts_precision"],
        overall["facts_recall"],
        overall["recommendation"],
        overall["stance"],
    )

    log.info("threshold sweep, selection tasks %s:", sorted(select_on))
    picked = np.isin(owner, list(select_on))
    chosen, best_scored = select_threshold(
        label[picked], margin[picked], allowed=allowed[picked], thresholds=THRESHOLDS
    )
    best = best_scored["f1"]
    for threshold in THRESHOLDS:
        if abs(threshold % 1.0) < 1e-9:
            stated = margin[picked] > threshold
            scored = fact_scores(label[picked], stated)
            log.info(
                "  %+5.1f  P %.3f  R %.3f  F1 %.3f  ruled out %.0f%%",
                threshold,
                scored["precision"],
                scored["recall"],
                scored["f1"],
                100.0 * ruled_out_rate(stated, allowed[picked]),
            )

    held = np.isin(owner, list(report_on))
    at_configured = fact_scores(label[held], margin[held] > args.threshold)
    at_chosen = fact_scores(label[held], margin[held] > chosen)
    held_ruled_out = ruled_out_rate(margin[held] > chosen, allowed[held])
    held_floor = ruled_out_rate(label[held], allowed[held])
    log.info(
        "labels themselves rule the briefing out on %.0f%% of selection and %.0f%% of "
        "reporting messages, which is the floor no threshold can beat",
        100.0 * ruled_out_rate(label[picked], allowed[picked]),
        100.0 * held_floor,
    )
    if held_ruled_out > held_floor:
        log.warning(
            "threshold %+.2f stays at the label floor on the selection tasks but rules out "
            "%.0f%% of reporting-task messages against a %.0f%% floor; it does not generalize",
            chosen,
            100.0 * held_ruled_out,
            100.0 * held_floor,
        )
    log.info(
        "chosen threshold %+.2f (selection F1 %.3f); on reporting tasks %s:",
        chosen,
        best,
        sorted(report_on),
    )
    log.info(
        "  %+5.2f  P %.3f  R %.3f  F1 %.3f  ruled out %.0f%%",
        args.threshold,
        at_configured["precision"],
        at_configured["recall"],
        at_configured["f1"],
        100.0 * ruled_out_rate(margin[held] > args.threshold, allowed[held]),
    )
    log.info(
        "  %+5.2f  P %.3f  R %.3f  F1 %.3f  ruled out %.0f%%",
        chosen,
        at_chosen["precision"],
        at_chosen["recall"],
        at_chosen["f1"],
        100.0 * held_ruled_out,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )
    parser = argparse.ArgumentParser(
        description="hand-label messages and score the parser against them"
    )
    parser.add_argument(
        "--draws",
        required=True,
        help="output directory written by experiments/sample.py",
    )
    parser.add_argument("--out", type=Path, default=Path("data/labels/labels.json"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--evaluate", action="store_true", help="score the parser instead of labelling"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()

    evaluate(args) if args.evaluate else label(args)


if __name__ == "__main__":
    main()
