from __future__ import annotations

import argparse
import math

DECISIONS_PER_TASK = {"single_agent_full_disclosure": 1, "direct_llm_team": 3}


def wilson(hits: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, which stays inside [0, 1] at small n.

    Args:
        hits: observed successes
        n: number of independent decisions
        z: normal quantile

    Returns:
        Lower and upper bound
    """
    if n == 0:
        return float("nan"), float("nan")
    p = hits / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    spread = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return centre - spread, centre + spread


def half_width(p: float, n: int) -> float:
    lo, hi = wilson(p * n, n)
    return (hi - lo) / 2.0


def separates(p_low: float, p_high: float, n_low: int, n_high: int) -> bool:
    """Whether two proportions have disjoint Wilson intervals at these counts.

    Disjointness is the conservative reading: intervals can overlap while a paired test
    still rejects, so this understates what a run can resolve

    Args:
        p_low: the smaller proportion
        p_high: the larger proportion
        n_low: decisions behind p_low
        n_high: decisions behind p_high

    Returns:
        True when the intervals do not overlap
    """
    _, hi = wilson(p_low * n_low, n_low)
    lo, _ = wilson(p_high * n_high, n_high)
    return hi < lo


def report(total_tasks: int, shards: int | None, pair: tuple[float, float] | None) -> None:
    label = f" ({shards} shards x {total_tasks // shards})" if shards else ""
    print(f"{total_tasks} tasks{label}")
    print()
    print(f"  {'baseline':32s} {'decisions':>9s} {'95% half-width at p=':>22s}")
    print(f"  {'':32s} {'':>9s} {'0.50':>7s} {'0.75':>7s} {'0.95':>7s}")
    for name, per in DECISIONS_PER_TASK.items():
        n = total_tasks * per
        print(
            f"  {name:32s} {n:9d} "
            f"{100 * half_width(0.50, n):6.1f}pp "
            f"{100 * half_width(0.75, n):6.1f}pp "
            f"{100 * half_width(0.95, n):6.1f}pp"
        )
    if pair is None:
        return
    low, high = sorted(pair)
    print()
    for name, per in DECISIONS_PER_TASK.items():
        n = total_tasks * per
        lo, hi = wilson(low * n, n)
        verdict = "separable" if separates(low, high, n, n) else "not separable"
        print(
            f"  {name:32s} {low:.2f} reads [{lo:.3f}, {hi:.3f}], "
            f"against {high:.2f}: {verdict}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="how many tasks the baseline comparisons need"
    )
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--tasks-per-shard", type=int, default=25)
    parser.add_argument(
        "--separate",
        type=float,
        nargs=2,
        metavar=("P", "Q"),
        help="two accuracies to check for a resolvable difference",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="sweep tasks-per-shard rather than report one setting",
    )
    args = parser.parse_args()

    if args.table:
        pair = tuple(args.separate) if args.separate else None
        header = f"{'per shard':>9s} {'tasks':>6s} {'full-disc n':>12s} {'half-width':>11s}"
        if pair:
            header += f" {f'{min(pair):.2f} vs {max(pair):.2f}':>15s}"
        print(header)
        for per_shard in (4, 8, 13, 25, 32, 50):
            total = args.shards * per_shard
            n = total * DECISIONS_PER_TASK["single_agent_full_disclosure"]
            row = (
                f"{per_shard:9d} {total:6d} {n:12d} "
                f"{100 * half_width(0.75, n):10.1f}pp"
            )
            if pair:
                ok = separates(min(pair), max(pair), n, n)
                row += f" {'separable' if ok else 'not yet':>15s}"
            print(row)
        return 0

    report(
        args.shards * args.tasks_per_shard,
        args.shards,
        tuple(args.separate) if args.separate else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
