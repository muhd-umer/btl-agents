from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.receivers.base import fact_matrix
from btl.receivers.parse import NO_RECOMMENDATION, STANCES, Literal, Parser
from btl.seeding import derive_seed
from btl.types import Generation, Task


@dataclass(frozen=True)
class LiteralModel:
    """Estimated q(l | h), one table per literal field.

    Attributes:
        mention: (|H|, |P|) probability that each private fact is stated
        recommendation: (|H|, K + 1) distribution over recommended options, last entry none
        stance: (|H|, K, |STANCES|) distribution over the stance taken on each option
    """

    mention: np.ndarray
    recommendation: np.ndarray
    stance: np.ndarray


def fit(
    stated: np.ndarray,
    recommendation: np.ndarray,
    stance: np.ndarray,
    task: Task,
    samples: int,
    smoothing: float,
) -> LiteralModel:
    """Tabulate q(l | h, w), counting each field separately for every hypothesis.

    The mention table holds p_in = p(state f | f in h) per cell, and a single pooled
    p_out = p(state f | f not in h) wherever the hypothesis does not contain the fact, since a
    sender states a fact it was never given only by hallucinating or by the parser misreading

    Args:
        stated: (|H| * samples, |P|) which facts each draw stated, hypothesis-major
        recommendation: (|H| * samples,) recommended option, K meaning none
        stance: (|H| * samples, K) stance taken on each option
        task: the instance
        samples: draws per hypothesis
        smoothing: additive prior on each count

    Returns:
        The counted tables
    """
    hypotheses, options, alpha = len(task.hypotheses), task.num_options, smoothing
    contains = fact_matrix(task)
    fact_counts = stated.reshape(hypotheses, samples, -1).sum(1)
    p_in = (fact_counts + alpha) / (samples + 2 * alpha)
    p_out = (fact_counts[~contains].sum() + alpha) / (
        fact_counts[~contains].size * samples + 2 * alpha
    )
    mention = np.where(contains, p_in, p_out)

    rows = recommendation.reshape(hypotheses, samples)
    counts = np.stack(
        [(rows == code).sum(1) for code in range(options + 1)], axis=1
    ).astype(float)
    rec_table = (counts + alpha) / (samples + (options + 1) * alpha)

    block = stance.reshape(hypotheses, samples, options)
    stance_counts = np.stack(
        [(block == code).sum(1) for code in range(len(STANCES))], axis=2
    ).astype(float)
    stance_table = (stance_counts + alpha) / (samples + len(STANCES) * alpha)

    return LiteralModel(mention=mention, recommendation=rec_table, stance=stance_table)


def encode(
    literals: Sequence[Literal], task: Task
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split parsed messages into the three field arrays the model is fitted on.

    Args:
        literals: parsed messages
        task: the instance

    Returns:
        Fact flags (M, |P|), recommendation codes (M,) with K meaning none, stances (M, K)
    """
    facts = np.array([lit.facts for lit in literals], dtype=bool)
    recommendation = np.array(
        [
            (
                task.num_options
                if lit.recommendation == NO_RECOMMENDATION
                else lit.recommendation
            )
            for lit in literals
        ]
    )
    stance = np.array([lit.stances for lit in literals])
    return facts, recommendation, stance


class PragmaticLiteral:
    """O = p(l | h, w) for the literal content l = L(m), estimated by sampling the sender."""

    name = "pragmatic_literal"

    def __init__(
        self,
        backend: LMBackend,
        parser: Parser,
        max_tokens: int,
        samples: int = 16,
        smoothing: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.backend = backend
        self.parser = parser
        self.max_tokens = max_tokens
        self.samples = samples
        self.smoothing = smoothing
        self.seed = seed
        self._cache: dict[tuple[str, tuple[str, ...]], LiteralModel] = {}

    def model(self, task: Task, transcript: Sequence[str]) -> LiteralModel:
        """Fit q(l | h, w) by drawing `samples` messages from every hypothesis.

        Args:
            task: the instance
            transcript: the dialogue so far, which the sender conditions on

        Returns:
            The fitted tables
        """
        key = (task.digest, tuple(transcript))
        if key in self._cache:
            return self._cache[key]

        tokenizer = self.backend.tokenizer()
        hypotheses = len(task.hypotheses)
        prompts, seeds = [], []
        for h in range(hypotheses):
            prefix = sender_prefix_ids(
                tokenizer, task, task.hypothesis_text(h), transcript
            )
            for draw in range(self.samples):
                prompts.append(prefix)
                seeds.append(
                    derive_seed(
                        self.seed, "pragmatic", task.digest, tuple(transcript), h, draw
                    )
                )

        drafts = self.backend.generate(prompts, max_tokens=self.max_tokens, seeds=seeds)
        stated, recommendation, stance = encode(
            self.parser.parse(task, [draft.text for draft in drafts]), task
        )

        fitted = fit(stated, recommendation, stance, task, self.samples, self.smoothing)

        self._cache[key] = fitted
        return fitted

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        fitted = self.model(task, transcript)
        stated, recommendation, stance = encode(
            self.parser.parse(task, [message.text for message in messages]), task
        )

        present, absent = np.log(fitted.mention), np.log1p(-fitted.mention)
        total = np.where(
            stated[:, None, :], present[None, :, :], absent[None, :, :]
        ).sum(axis=2)
        total = total + np.log(fitted.recommendation.T[recommendation])
        for option in range(task.num_options):
            total = total + np.log(fitted.stance[:, option, :].T[stance[:, option]])
        return total
