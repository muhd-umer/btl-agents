from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.receivers.parse import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    Parser,
    private_facts,
    stated_facts,
)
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


def encode(
    literals: Sequence[Literal], task: Task
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split parsed messages into the three field arrays the model is factored over.

    Args:
        literals: parsed messages
        task: the instance

    Returns:
        Fact flags (M, |P|), recommendation codes (M,) with K meaning none, stances (M, K)
    """
    facts = stated_facts(literals)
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
    """O = p(l | h, w) for the literal content l = L(m), estimated by sampling the sender.

    l ranges over a space far larger than any sample budget can fill, so the fields are
    modelled as conditionally independent given h. That reads omissions, which the naive
    receiver cannot, but not correlations between which things get said together
    """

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
        """Fit q(l | h, w) by drawing messages from every hypothesis and parsing them.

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
        facts, recommendation, stance = encode(
            self.parser.parse(task, [draft.text for draft in drafts]), task
        )

        alpha, options = self.smoothing, task.num_options
        mention = (facts.reshape(hypotheses, self.samples, -1).sum(1) + alpha) / (
            self.samples + 2 * alpha
        )

        recommendation = recommendation.reshape(hypotheses, self.samples)
        counts = np.stack(
            [(recommendation == code).sum(1) for code in range(options + 1)], axis=1
        ).astype(float)
        recommendation_table = (counts + alpha) / (self.samples + (options + 1) * alpha)

        stance = stance.reshape(hypotheses, self.samples, options)
        stance_counts = np.stack(
            [(stance == code).sum(1) for code in range(len(STANCES))], axis=2
        ).astype(float)
        stance_table = (stance_counts + alpha) / (self.samples + len(STANCES) * alpha)

        fitted = LiteralModel(
            mention=mention, recommendation=recommendation_table, stance=stance_table
        )
        self._cache[key] = fitted
        return fitted

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        fitted = self.model(task, transcript)
        facts, recommendation, stance = encode(
            self.parser.parse(task, [message.text for message in messages]), task
        )

        present, absent = np.log(fitted.mention), np.log1p(-fitted.mention)
        total = np.where(
            facts[:, None, :], present[None, :, :], absent[None, :, :]
        ).sum(axis=2)
        total = total + np.log(fitted.recommendation.T[recommendation])
        for option in range(task.num_options):
            total = total + np.log(fitted.stance[:, option, :].T[stance[:, option]])
        return total


def pragmatic_fields(task: Task) -> int:
    return len(private_facts(task)) + 1 + task.num_options
