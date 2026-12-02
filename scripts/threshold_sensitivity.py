from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.logging import RichHandler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btl.lm.backend import VLLMBackend, enable_batch_invariance
from btl.metrics.information import recovered_information
from btl.receivers.base import fact_matrix
from btl.receivers.exact import ExactDecoder
from btl.receivers.parse import LiteralParser
from btl.receivers.pragmatic import PragmaticLiteral, fit, validate_fit_draws
from btl.records import load_draws, load_tasks, save_frame

console = Console()
log = logging.getLogger("threshold_sensitivity")


def bits_at(task, scores, draft_scores, truth, threshold, samples, smoothing):
    """Recovered bits for the two parser-dependent receivers at one threshold.

    Only the threshold changes between calls, so every expensive quantity is passed in already
    scored and this is pure numpy. The exact decoder reads token ids rather than the parse, so
    its bits are the same at every threshold and are computed once by the caller

    Args:
        task: the instance
        scores: FieldScores for the estimator messages
        draft_scores: FieldScores for the sender draws the pragmatic tables are fitted on
        truth: (S,) index of the true hypothesis per estimator message
        threshold: the fact-margin threshold to apply
        samples: pragmatic draws per hypothesis
        smoothing: additive prior on each count

    Returns:
        Naive bits, pragmatic bits, and the rate at which naive ruled the truth out
    """
    contains = fact_matrix(task)
    stated = scores.margins > threshold
    consistent = ~np.any(stated[:, None, :] & ~contains[None, :, :], axis=2)
    naive_scores = np.where(consistent, 0.0, -np.inf)

    tables = fit(
        draft_scores.margins > threshold,
        draft_scores.recommendation.argmax(axis=1),
        draft_scores.stance.argmax(axis=2),
        task,
        samples,
        smoothing,
        calibrate=True,
    )

    w_mention, w_rec, w_stance = tables.weights
    present, absent = np.log(tables.mention), np.log1p(-tables.mention)
    ll = w_mention * np.where(
        stated[:, None, :], present[None, :, :], absent[None, :, :]
    ).sum(axis=2)
    ll = ll + w_rec * np.log(
        tables.recommendation.T[scores.recommendation.argmax(axis=1)]
    )
    stance_choice = scores.stance.argmax(axis=2)
    for option in range(task.num_options):
        ll = ll + w_stance * np.log(
            tables.stance[:, option, :].T[stance_choice[:, option]]
        )

    try:
        naive = recovered_information(naive_scores, truth, task.log_prior)
        naive_bits, ruled_out = naive.bits, naive.ruled_out
    except ZeroDivisionError:
        naive_bits, ruled_out = None, 1.0
    pragmatic_bits = recovered_information(ll, truth, task.log_prior).bits
    return naive_bits, pragmatic_bits, ruled_out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )
    parser = argparse.ArgumentParser(
        description="how much the recovered bits depend on the parser's fact threshold"
    )
    parser.add_argument("--draws", required=True)
    parser.add_argument("--fit-draws-dir", required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/threshold_sensitivity.parquet")
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--smoothing", type=float, default=0.5)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[-20.0, -16.0, -13.0, -11.0, -8.25, -5.0, -2.0, 0.0, 3.0],
    )
    args = parser.parse_args()

    enable_batch_invariance()
    source = Path(args.draws)
    tasks = load_tasks(source / "tasks.json")
    draws = load_draws(source / "draws.parquet")

    backend = VLLMBackend(
        model=args.model,
        max_model_len=4096,
        gpu_memory_utilization=0.6,
        enforce_eager=False,
        batch_invariant=True,
        seed=0,
    )
    store = Path(args.fit_draws_dir)
    validate_fit_draws(
        store, model=args.model, max_tokens=args.max_tokens, seed=0, budget=None
    )
    literal = LiteralParser(backend)
    decoder = ExactDecoder(backend)
    pragmatic = PragmaticLiteral(
        backend,
        literal,
        max_tokens=args.max_tokens,
        samples=args.samples,
        smoothing=args.smoothing,
        seed=0,
        fit_draws_dir=store,
    )

    rows = []
    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        truth = np.array([d.hypothesis for d in samples])
        texts = [d.generation.text for d in samples]

        log.info(
            "task %d: scoring %d messages and the fitted draws once", index, len(texts)
        )
        scores = literal.score(task, texts)
        drafts = pragmatic.fit_draws(task, ())
        draft_scores = literal.score(task, [d.generation.text for d in drafts])
        exact_bits = recovered_information(
            decoder.log_likelihoods(task, [d.generation for d in samples], ()),
            truth,
            task.log_prior,
        ).bits

        for threshold in args.thresholds:
            naive_bits, pragmatic_bits, ruled_out = bits_at(
                task,
                scores,
                draft_scores,
                truth,
                threshold,
                args.samples,
                args.smoothing,
            )
            rows.append(
                {
                    "task": index,
                    "threshold": threshold,
                    "naive_bits": naive_bits,
                    "pragmatic_bits": pragmatic_bits,
                    "exact_bits": exact_bits,
                    "naive_ruled_out": ruled_out,
                    "pragmatic_gain": (
                        None if naive_bits is None else pragmatic_bits - naive_bits
                    ),
                    "form_gain": exact_bits - pragmatic_bits,
                }
            )
            log.info(
                "  tau %+6.2f  naive %s  pragmatic %.3f  exact %.3f  form gain %.3f  ruled out %.0f%%",
                threshold,
                "n/a   " if naive_bits is None else f"{naive_bits:.3f}",
                pragmatic_bits,
                exact_bits,
                exact_bits - pragmatic_bits,
                100.0 * ruled_out,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_frame(args.out, rows)
    log.info("wrote %s", args.out)

    import polars as pl

    frame = pl.DataFrame(rows)
    pooled = (
        frame.group_by("threshold")
        .agg(
            pl.col("form_gain").mean(),
            pl.col("pragmatic_gain").mean(),
            pl.col("naive_ruled_out").mean(),
        )
        .sort("threshold")
    )
    log.info("pooled over tasks:\n%s", pooled)


if __name__ == "__main__":
    main()
