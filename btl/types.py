from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Vocabulary:
    """Nouns a scene lends to the scene-agnostic parsers.

    L(m) reads messages better when the question is phrased in the scene's own terms, so the
    wording is supplied rather than hard-coded or stripped out
    """

    speaker_noun: str
    group_noun: str
    option_noun: str
    options_noun: str
    choice_noun: str


@dataclass(frozen=True)
class Observation:
    """A thing an agent might know, with what it should do to the decision.

    Templates name options by slot so the same observation can land on any of them, and a task
    never uses a template twice, which keeps two facts in one pool from reading as
    near-paraphrases of each other

    Attributes:
        text: the observation, with {a} and optionally {b} to bind
        primary: effect on option a
        secondary: effect on option b, for comparative observations
    """

    text: str
    primary: float
    secondary: float = 0.0

    @property
    def comparative(self) -> bool:
        return "{b}" in self.text


@dataclass(frozen=True)
class Scene:
    """Everything that names what a decision is about.

    Carried on the Task rather than read from a module global, so several scenes coexist in
    one process and a task can never be rendered or parsed in another scene's voice
    """

    name: str
    preamble: str
    option_names: tuple[str, ...]
    observations: tuple[Observation, ...]
    options_heading: str
    shared_heading: str
    briefing_heading: str
    sender_instruction: str
    vocabulary: Vocabulary


@dataclass(frozen=True)
class Fact:
    """One consideration, with what it does to every option's score."""

    text: str
    effects: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class Task:
    """One hidden-profile instance: a fact pool, a public subset, and private briefings.

    Every agent draws its briefing independently from the same hypothesis set H. A shared
    private pool is what makes |H| tens of elements rather than a handful; disjoint per-agent
    pools would leave about six briefings each. Overlap between agents is therefore allowed,
    and the uniform per-agent prior used by the information measures is exactly the marginal
    the generator draws from
    """

    scene: Scene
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

    @cached_property
    def digest(self) -> str:
        """Content hash identifying this instance.

        Used as a cache key by receivers that hold state across tasks, where object identity
        would be reused after a task is garbage collected

        Returns:
            A 16-character hex digest
        """
        payload = repr(
            (
                self.scene,
                self.options,
                self.facts,
                self.shared,
                self.hypotheses,
                self.briefings,
            )
        ).encode()
        return hashlib.blake2b(payload, digest_size=8).hexdigest()

    @cached_property
    def effects(self) -> np.ndarray:
        return np.array([fact.effects for fact in self.facts])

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

    Dialogue turns, estimator samples and the draws a receiver fits on share this record so
    that every downstream receiver, control and mismatch decoder reads one table

    Attributes:
        task: index into the run's tasks, or -1 for a draw whose store is already keyed by
            the task it belongs to
        kind: "dialogue" for a turn in a rollout, "estimator" for an independent draw used by
            the information estimates, "fit" for one of the per-hypothesis draws the pragmatic
            receiver fits its tables on
        index: turn number for a dialogue draw, sample number for an estimator or fit one
        speaker: the agent that spoke, or -1 for a draw with no agent identity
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
