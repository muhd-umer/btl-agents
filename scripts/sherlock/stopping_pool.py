from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btl.reporting import fmt, verdict


def load(run_dir: Path) -> pl.DataFrame:
    """Concatenate every shard's per-task rows, keeping task ids globally unique.

    Args:
        run_dir: directory holding shard-*/stopping.parquet

    Returns:
        One row per (shard, task, receiver, lambda)

    Raises:
        FileNotFoundError: if no shard produced a sweep
    """
    frames = []
    for shard in sorted(
        (d for d in run_dir.glob("shard-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[1]),
    ):
        path = shard / "stopping.parquet"
        if not path.exists():
            print(f"  skipping {shard.name}: no sweep yet")
            continue
        index = int(shard.name.split("-")[1])
        frames.append(
            pl.read_parquet(path).with_columns(
                (pl.col("task") + index * 100_000).alias("task"),
                pl.lit(index).alias("shard"),
            )
        )
    if not frames:
        raise FileNotFoundError(f"no shard under {run_dir} produced stopping.parquet")
    return pl.concat(frames, how="vertical_relaxed")


def bootstrap(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    """Percentile interval over tasks, the independent unit here as elsewhere."""
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[picks].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="pool the SPEAK/STOP shards into one accuracy-against-tokens curve"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    frame = load(args.run_dir)
    tasks = frame["task"].n_unique()
    print(f"{frame['shard'].n_unique()} shards, {tasks} tasks")

    curve = []
    for name in frame["receiver"].unique(maintain_order=True).to_list():
        reference = frame.filter((pl.col("receiver") == name) & (pl.col("lam") < 0.0))
        if reference.is_empty():
            raise ValueError(
                f"{name} has no subsidised arm; the sweep needs one lam below zero to "
                "recover always-speak, the policy the rule is scored against"
            )
        accuracy_ref = float(reference["accuracy"].to_numpy().astype(float).mean())
        tokens_ref = float(reference["tokens"].to_numpy().astype(float).mean())
        print(f"\n{name}  (always-speak: {tokens_ref:.0f} tok, acc {accuracy_ref:.3f})")
        print(
            f"  {'lam':>8s} {'tokens':>8s} {'msgs':>6s} {'accuracy':>22s} "
            f"{'rule R':>8s} {'always R':>9s}  {'silent':>7s}"
        )
        for lam in sorted(set(frame["lam"].to_list())):
            sub = frame.filter((pl.col("receiver") == name) & (pl.col("lam") == lam))
            accuracy = sub["accuracy"].to_numpy().astype(float)
            lo, hi = bootstrap(accuracy, args.draws, args.seed)
            tokens = float(sub["tokens"].mean())
            reward = None if lam < 0.0 else float(accuracy.mean()) - lam * tokens
            always = None if lam < 0.0 else accuracy_ref - lam * tokens_ref
            entry = {
                "receiver": name,
                "lam": float(lam),
                "tasks": sub.height,
                "mean_tokens": tokens,
                "mean_messages": float(sub["messages"].mean()),
                "accuracy": float(accuracy.mean()),
                "accuracy_lo": lo,
                "accuracy_hi": hi,
                "reward": reward,
                "reference_reward": always,
                "verdict": verdict(reward, always),
                "silent_tasks": int((sub["messages"] == 0).sum()),
                "collapsed_tasks": int(sub["collapsed"].sum()),
            }
            curve.append(entry)
            print(
                f"  {lam:8.4f} {tokens:8.1f} {entry['mean_messages']:6.2f} "
                f"{accuracy.mean():8.3f} [{lo:.3f}, {hi:.3f}] "
                f"{fmt(reward, '+.3f', 'n/a'):>8s} {fmt(always, '+.3f', 'n/a'):>9s}  "
                f"{entry['silent_tasks']:3d}/{sub.height:<3d}"
            )

    priced = [e for e in curve if e["reference_reward"] is not None]
    lost = [e for e in priced if e["verdict"] == "always"]
    tied = [e for e in priced if e["verdict"] == "tie"]
    if lost:
        print(
            f"\nalways-speak scores higher on {len(lost)} of {len(priced)} priced arms, "
            f"up to lam {max(e['lam'] for e in lost):g}"
        )
    if tied:
        print(
            f"\nthe rule matches always-speak exactly on {len(tied)} of "
            f"{len(priced)} priced arms"
        )

    destination = args.run_dir / "stopping_pooled.json"
    destination.write_text(
        json.dumps({"tasks": tasks, "curve": curve}, indent=2, default=str)
    )
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
