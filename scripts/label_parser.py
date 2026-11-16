from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.logging import RichHandler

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


THRESHOLDS = tuple(float(t) for t in np.arange(-30.0, 4.01, 0.25))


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


def evaluate(args) -> None:
    """Score the parser against the labels and choose the fact threshold on held-out tasks.

    The threshold trades the precision of the stated-or-not answer for its recall, so it is
    picked on one half of the tasks and reported on the other
    """
    from btl.lm.backend import VLLMBackend

    records = json.loads(args.out.read_text())
    if not records:
        raise ValueError(f"{args.out} holds no labels; run without --evaluate first")
    tasks = load_tasks(Path(args.draws) / "tasks.json")

    task_ids = sorted({row["task"] for row in records})
    half = len(task_ids) // 2
    if half == 0:
        raise ValueError("need at least two tasks of labels to split selection from reporting")
    select_on, report_on = set(task_ids[:half]), set(task_ids[half:])

    backend = VLLMBackend(
        model=args.model, max_model_len=4096, gpu_memory_utilization=0.6
    )
    parser = LiteralParser(backend)

    rows, margins, labels, owners = [], [], [], []
    for index in task_ids:
        block = [row for row in records if row["task"] == index]
        texts = [row["text"] for row in block]
        rows += list(zip(block, parser.parse(tasks[index], texts)))
        margins.append(parser.fact_margins(tasks[index], texts))
        labels.append(np.array([row["facts"] for row in block], dtype=bool))
        owners += [index] * len(block)

    margin = np.concatenate(margins)
    label = np.concatenate(labels)
    owner = np.array(owners)

    overall = field_scores(rows)
    log.info(
        "at the current threshold 0.0: facts F1 %.3f (P %.3f R %.3f)  recommendation %.3f  stance %.3f",
        overall["facts"],
        overall["facts_precision"],
        overall["facts_recall"],
        overall["recommendation"],
        overall["stance"],
    )

    chosen, best = 0.0, -1.0
    log.info("threshold sweep, selection tasks %s:", sorted(select_on))
    picked = np.isin(owner, list(select_on))
    for threshold in THRESHOLDS:
        scored = fact_scores(label[picked], margin[picked] > threshold)
        if scored["f1"] > best:
            chosen, best = threshold, scored["f1"]
        if abs(threshold % 1.0) < 1e-9:
            log.info(
                "  %+5.1f  P %.3f  R %.3f  F1 %.3f",
                threshold,
                scored["precision"],
                scored["recall"],
                scored["f1"],
            )

    held = np.isin(owner, list(report_on))
    at_zero = fact_scores(label[held], margin[held] > 0.0)
    at_chosen = fact_scores(label[held], margin[held] > chosen)
    log.info(
        "chosen threshold %+.2f (selection F1 %.3f); on reporting tasks %s:",
        chosen,
        best,
        sorted(report_on),
    )
    log.info(
        "   0.00  P %.3f  R %.3f  F1 %.3f",
        at_zero["precision"],
        at_zero["recall"],
        at_zero["f1"],
    )
    log.info(
        "  %+5.2f  P %.3f  R %.3f  F1 %.3f",
        chosen,
        at_chosen["precision"],
        at_chosen["recall"],
        at_chosen["f1"],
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
    args = parser.parse_args()

    evaluate(args) if args.evaluate else label(args)


if __name__ == "__main__":
    main()
