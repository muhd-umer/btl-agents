from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.env.dialogue import draw_contexts
from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.types import Draw, Task


def replay_err(
    backend: LMBackend,
    task: Task,
    draws: Sequence[Draw],
    estimator_transcript: Sequence[str] = (),
    budget: int | None = None,
) -> np.ndarray:
    """Difference between a message's generation logprob and its score under the same prompt.

    The sender reports log pi(m | prefix) while decoding one token at a time; the decoder
    recomputes it in a single prefill.

    Args:
        backend: the scoring backend
        task: the instance the draws belong to
        draws: every draw of that task
        estimator_transcript: transcript that estimator draws were conditioned on
        budget: word cap the draws were generated under

    Returns:
        One signed error in nats per draw, scored minus generated
    """
    tokenizer = backend.tokenizer()
    contexts = draw_contexts(task, draws, estimator_transcript=estimator_transcript)
    prefixes = [
        sender_prefix_ids(
            tokenizer,
            task,
            task.hypothesis_text(d.hypothesis),
            transcript,
            budget=budget,
        )
        for d, transcript in contexts
    ]
    spans = [list(d.generation.token_ids) for d, _ in contexts]
    scored = backend.score(prefixes, spans)
    return np.array(
        [s - d.generation.cumulative_logprob for s, (d, _) in zip(scored, contexts)]
    )


def batch_invariance_err(
    backend: LMBackend,
    task: Task,
    span_ids: Sequence[int],
    transcript: Sequence[str] = (),
    budget: int | None = None,
) -> dict[str, float]:
    """How much hypothesis scores move when only the batch they were scored in changes.

    The posterior depends on differences between hypotheses, so an error common to all of them
    cancels and only the relative error, the one in those differences, matters.

    Args:
        backend: the scoring backend
        task: the instance
        span_ids: a message to score under every hypothesis
        transcript: the history to condition on
        budget: word cap the message was generated under

    Returns:
        Absolute and relative error in nats, for a repeated call and for one call per hypothesis
    """
    tokenizer = backend.tokenizer()
    prefixes = [
        sender_prefix_ids(
            tokenizer, task, task.hypothesis_text(h), transcript, budget=budget
        )
        for h in range(len(task.hypotheses))
    ]
    spans = [list(span_ids)] * len(prefixes)

    def spread(a: list[float], b: list[float]) -> tuple[float, float]:
        diffs = [y - x for x, y in zip(a, b)]
        if not diffs:
            return 0.0, 0.0
        return max(abs(d) for d in diffs), max(diffs) - min(diffs)

    together = backend.score(prefixes, spans)
    repeated = backend.score(prefixes, spans)
    singly = [backend.score([prefix], [list(span_ids)])[0] for prefix in prefixes]

    repeat_err, repeat_rel_err = spread(together, repeated)
    single_err, single_rel_err = spread(together, singly)
    return {
        "repeat_err": repeat_err,
        "repeat_rel_err": repeat_rel_err,
        "single_err": single_err,
        "single_rel_err": single_rel_err,
    }
