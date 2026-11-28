from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from btl.env.scenes import get_scene
from btl.types import Draw, Fact, Generation, Task

DRAW_SCHEMA = {
    "task": pl.Int64,
    "kind": pl.Utf8,
    "index": pl.Int64,
    "speaker": pl.Int64,
    "hypothesis": pl.Int64,
    "seed": pl.Int64,
    "prompt_hash": pl.Utf8,
    "token_ids": pl.List(pl.Int64),
    "text": pl.Utf8,
    "finish_reason": pl.Utf8,
    "cumulative_logprob": pl.Float64,
}


def save_tasks(path: Path, tasks: Sequence[Task]) -> None:
    """Write task instances as json.

    Args:
        path: destination file
        tasks: instances in index order
    """
    payload = [
        {
            "scene": task.scene.name,
            "options": list(task.options),
            "facts": [{"text": f.text, "effects": list(f.effects)} for f in task.facts],
            "shared": list(task.shared),
            "hypotheses": [list(h) for h in task.hypotheses],
            "briefings": list(task.briefings),
            "best_option": task.best_option,
        }
        for task in tasks
    ]
    path.write_text(json.dumps(payload, indent=2))


def load_tasks(path: Path) -> list[Task]:
    return [
        Task(
            scene=get_scene(entry["scene"]),
            options=tuple(entry["options"]),
            facts=tuple(
                Fact(text=f["text"], effects=tuple(f["effects"]))
                for f in entry["facts"]
            ),
            shared=tuple(entry["shared"]),
            hypotheses=tuple(tuple(h) for h in entry["hypotheses"]),
            briefings=tuple(entry["briefings"]),
            best_option=entry["best_option"],
        )
        for entry in json.loads(path.read_text())
    ]


def save_draws(path: Path, draws: Sequence[Draw]) -> None:
    """Write sampled messages so every later receiver scores the same text.

    Args:
        path: destination parquet file
        draws: the draws to write
    """
    rows = [
        {
            "task": d.task,
            "kind": d.kind,
            "index": d.index,
            "speaker": d.speaker,
            "hypothesis": d.hypothesis,
            "seed": d.seed,
            "prompt_hash": d.prompt_hash,
            "token_ids": list(d.generation.token_ids),
            "text": d.generation.text,
            "finish_reason": d.generation.finish_reason,
            "cumulative_logprob": d.generation.cumulative_logprob,
        }
        for d in draws
    ]
    pl.DataFrame(rows, schema=DRAW_SCHEMA).write_parquet(path)


def load_draws(path: Path) -> list[Draw]:
    return [
        Draw(
            task=row["task"],
            kind=row["kind"],
            index=row["index"],
            speaker=row["speaker"],
            hypothesis=row["hypothesis"],
            seed=row["seed"],
            prompt_hash=row["prompt_hash"],
            generation=Generation(
                token_ids=tuple(row["token_ids"]),
                text=row["text"],
                finish_reason=row["finish_reason"],
                cumulative_logprob=row["cumulative_logprob"],
            ),
        )
        for row in pl.read_parquet(path).iter_rows(named=True)
    ]


def save_frame(path: Path, rows: Sequence[dict]) -> None:
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(path)


def load_frame(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def read_sender_model(source: Path) -> str | None:
    """Read the sender model name from a sample directory's metadata.json, if present."""
    meta_path = source / "metadata.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text()).get("model")


def save_metadata(path: Path, metadata: dict) -> None:
    """Record the conditions a results file was produced under.

    The measured numerical noise floor lives here, so no figure can be read without the
    resolution it was measured at

    Args:
        path: destination json file
        metadata: model, engine settings, noise floor, config
    """
    path.write_text(json.dumps(metadata, indent=2, default=str))
