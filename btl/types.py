from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Fact:
    """One consideration bearing on a single option.

    The rendered text is carried alongside the effect so a fact is self-describing and can be
    round-tripped through a records file without the generator that produced it
    """

    option: int
    text: str
    value: float


@dataclass(frozen=True, eq=False)
class Task:
    """One hidden-profile instance: a fact pool, a public subset, and private briefings.

    Every agent draws its briefing independently from the same hypothesis set H. A shared
    private pool is what makes |H| tens of elements rather than a handful; disjoint per-agent
    pools would leave about six briefings each. Overlap between agents is therefore allowed,
    and the uniform per-agent prior used by the information measures is exactly the marginal
    the generator draws from
    """

    options: tuple[str, ...]
    facts: tuple[Fact, ...]
    shared: tuple[int, ...]
    hypotheses: tuple[tuple[int, ...], ...]
    briefings: tuple[int, ...]
    best_option: int

    @property
    def num_agents(self) -> int:
        return len(self.briefings)

    @property
    def num_options(self) -> int:
        return len(self.options)

    @property
    def digest(self) -> str:
        """Content hash identifying this instance.

        Used as a cache key by receivers that hold state across tasks, where object identity
        would be reused after a task is garbage collected

        Returns:
            A 16-character hex digest
        """
        payload = repr(
            (self.options, self.facts, self.shared, self.hypotheses, self.briefings)
        ).encode()
        return hashlib.blake2b(payload, digest_size=8).hexdigest()

    @cached_property
    def effects(self) -> np.ndarray:
        matrix = np.zeros((len(self.facts), self.num_options))
        for index, fact in enumerate(self.facts):
            matrix[index, fact.option] = fact.value
        return matrix

    @cached_property
    def log_prior(self) -> np.ndarray:
        return np.full(len(self.hypotheses), -np.log(len(self.hypotheses)))

    def fact_text(self, index: int) -> str:
        return self.facts[index].text

    def hypothesis_text(self, index: int) -> list[str]:
        return [self.facts[f].text for f in self.hypotheses[index]]

    def hypothesis_masks(self) -> np.ndarray:
        """Boolean (|H|, |F|) incidence matrix used to union fact sets without python loops.

        Returns:
            An array whose row h is True at every fact index that hypothesis h contains
        """
        masks = np.zeros((len(self.hypotheses), len(self.facts)), dtype=bool)
        for row, hypothesis in enumerate(self.hypotheses):
            masks[row, list(hypothesis)] = True
        return masks

    def shared_mask(self) -> np.ndarray:
        mask = np.zeros(len(self.facts), dtype=bool)
        mask[list(self.shared)] = True
        return mask

    def option_scores(self, fact_mask: np.ndarray) -> np.ndarray:
        return fact_mask.astype(np.float64) @ self.effects


@dataclass(frozen=True)
class Generation:
    """A sampled message, kept as token ids rather than text.

    cumulative_logprob is the sender's own log pi(m | prefix) as reported at generation time.
    The replay control scores the same span through the prefill path and compares the two,
    which is the strongest available check that the exact decoder reads the same policy the
    sender sampled from
    """

    token_ids: tuple[int, ...]
    text: str
    finish_reason: str
    cumulative_logprob: float

    @property
    def tokens(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class Draw:
    """One saved message, enough to re-score it later without regenerating.

    Dialogue turns and estimator samples share this record so that every downstream receiver,
    control and mismatch decoder reads one table

    Attributes:
        kind: "dialogue" for a turn in a rollout, "estimator" for an independent draw
            used by the information estimates
        index: turn number for a dialogue draw, sample number for an estimator draw
        speaker: the agent that spoke, or -1 for an estimator draw with no agent identity
        hypothesis: index into task.hypotheses of the briefing actually conditioned on
        prompt_hash: digest of the prompt token ids the message was sampled from
    """

    task: int
    kind: str
    index: int
    speaker: int
    hypothesis: int
    seed: int
    prompt_hash: str
    generation: Generation


@dataclass(frozen=True)
class Utterance:
    speaker: int
    generation: Generation
