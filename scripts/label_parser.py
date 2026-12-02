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


def mention_rates(stated: np.ndarray, allowed: np.ndarray) -> tuple[float, float]:
    """Rates at which a message states a fact its briefing holds, and one it does not.

    One observation per (message, fact) pair, which is the event the margin map fits as
    rate_in and rate_out. `ruled_out_rate` counts a different thing: it asks whether a message
    stated any out-of-briefing fact at all, so it compounds this rate over the facts the
    briefing leaves out and comes out several times larger

    Args:
        stated: boolean (M, |P|) parses
        allowed: boolean (M, |P|) facts the message's own briefing contains

    Returns:
        The in-briefing and out-of-briefing mention rates

    Raises:
        ValueError: on a shape mismatch, or if every cell falls on one side
    """
    if stated.shape != allowed.shape:
        raise ValueError(f"{stated.shape} parses but {allowed.shape} briefings")
    if allowed.all() or not allowed.any():
        raise ValueError("every labelled cell is on one side of the briefing")
    return float(stated[allowed].mean()), float(stated[~allowed].mean())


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
    """Score the parser against the labels.

    The margin map is fitted on draws whose briefings are known, so the labels are held out.
    The per-fact rate at which a labelled message states a fact outside its own briefing is
    the measured truth behind the fitted rate_out
    """
    records = json.loads(args.out.read_text())
    if not records:
        raise ValueError(f"{args.out} holds no labels; run without --evaluate first")
    tasks = load_tasks(Path(args.draws) / "tasks.json")
    validate_labels(records, tasks)

    from btl.lm.backend import VLLMBackend

    backend = VLLMBackend(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )
    parser = LiteralParser(backend)

    briefed = {
        (draw.task, draw.kind, draw.index): draw.hypothesis
        for draw in load_draws(Path(args.draws) / "draws.parquet")
    }

    rows, margins, labels, briefings = [], [], [], []
    for index in sorted({row["task"] for row in records}):
        block = [row for row in records if row["task"] == index]
        texts = [row["text"] for row in block]
        rows += list(zip(block, parser.parse(tasks[index], texts)))
        margins.append(parser.fact_margins(tasks[index], texts))
        labels.append(np.array([row["facts"] for row in block], dtype=bool))
        briefings.append(
            fact_matrix(tasks[index])[
                [briefed[(row["task"], row["kind"], row["index"])] for row in block]
            ]
        )

    margin = np.concatenate(margins)
    label = np.concatenate(labels)
    allowed = np.concatenate(briefings)

    overall = field_scores(rows)
    log.info(
        "at the parser argmax: facts F1 %.3f (P %.3f R %.3f)  recommendation %.3f  stance %.3f",
        overall["facts"],
        overall["facts_precision"],
        overall["facts_recall"],
        overall["recommendation"],
        overall["stance"],
    )
    label_in, label_out = mention_rates(label, allowed)
    parser_in, parser_out = mention_rates(margin > 0.0, allowed)
    log.info(
        "per-fact mention rate in briefing: %.1f%% by the labels, %.1f%% by the parser; "
        "outside it: %.2f%% and %.2f%%, the pair measure.py reports as rate_in and rate_out",
        100.0 * label_in,
        100.0 * parser_in,
        100.0 * label_out,
        100.0 * parser_out,
    )
    log.info(
        "messages stating any fact outside their own briefing: %.1f%% by the labels, %.1f%% "
        "by the parser; this is the share the naive receiver drops",
        100.0 * ruled_out_rate(label, allowed),
        100.0 * ruled_out_rate(margin > 0.0, allowed),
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
