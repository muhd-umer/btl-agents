from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from btl.backend import Generation, LMBackend
from btl.parse import literal_content, private_facts
from btl.prompts import sender_prefix_ids
from btl.tasks import Task


class Receiver(Protocol):
    name: str

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray: ...


def hypothesis_incidence(task: Task) -> np.ndarray:
    pool = private_facts(task)
    position = {fact: index for index, fact in enumerate(pool)}
    holds = np.zeros((len(task.hypotheses), len(pool)), dtype=bool)
    for row, hypothesis in enumerate(task.hypotheses):
        for fact in hypothesis:
            holds[row, position[fact]] = True
    return holds


class ExactDecoder:
    """O = pi_theta(m | c, h, w): the sender's own policy, evaluated by teacher forcing.

    Exact only while the decoder shares the sender's weights, prompt and sampling settings;
    messages are scored from their generated token ids rather than re-tokenized text, since
    the two can differ at a byte-pair boundary
    """

    name = "exact_decoder"

    def __init__(self, backend: LMBackend) -> None:
        self.backend = backend

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        tokenizer = self.backend.tokenizer()
        per_hypothesis = [
            sender_prefix_ids(tokenizer, task, task.hypothesis_text(h), transcript)
            for h in range(len(task.hypotheses))
        ]

        prefixes, spans = [], []
        for message in messages:
            for prefix in per_hypothesis:
                prefixes.append(prefix)
                spans.append(list(message.token_ids))

        scores = self.backend.score(prefixes, spans)
        return np.asarray(scores).reshape(len(messages), len(task.hypotheses))


class NaiveLiteral:
    """O = 1 iff the briefing contains every fact the message states.

    This is what a team of plain LLM agents does: take the stated facts at face value and
    read nothing into what was left out
    """

    name = "naive_literal"

    def __init__(self, backend: LMBackend) -> None:
        self.backend = backend

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        stated = literal_content(self.backend, task, [message.text for message in messages])
        holds = hypothesis_incidence(task)
        consistent = ~np.any(stated[:, None, :] & ~holds[None, :, :], axis=2)
        return np.where(consistent, 0.0, -np.inf)


class PragmaticLiteral:
    """O = p(l | h, w) for the literal content l = L(m), estimated by sampling the sender.

    The full distribution over l lives in a space of size 2^|P|, which S samples cannot fill,
    so mention of each fact is modelled as conditionally independent given h. The estimate
    therefore reads omissions, which the naive receiver cannot, but not correlations between
    which facts get mentioned together
    """

    name = "pragmatic_literal"

    def __init__(
        self,
        backend: LMBackend,
        max_tokens: int,
        samples: int = 16,
        smoothing: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.backend = backend
        self.max_tokens = max_tokens
        self.samples = samples
        self.smoothing = smoothing
        self.seed = seed
        self._cache: dict[tuple[str, ...], np.ndarray] = {}

    def mention_table(self, task: Task, transcript: Sequence[str]) -> np.ndarray:
        """Estimate p(l_f = 1 | h, w) for every hypothesis and private fact.

        Args:
            task: the instance
            transcript: the dialogue so far, which the sender conditions on

        Returns:
            A (|H|, |P|) array of mention probabilities
        """
        key = tuple(transcript)
        if key in self._cache:
            return self._cache[key]

        tokenizer = self.backend.tokenizer()
        prompts, seeds = [], []
        for h in range(len(task.hypotheses)):
            prefix = sender_prefix_ids(tokenizer, task, task.hypothesis_text(h), transcript)
            for draw in range(self.samples):
                prompts.append(prefix)
                seeds.append(self.seed + h * self.samples + draw)

        drafts = self.backend.generate(prompts, max_tokens=self.max_tokens, seeds=seeds)
        stated = literal_content(self.backend, task, [draft.text for draft in drafts])
        counts = stated.reshape(len(task.hypotheses), self.samples, -1).sum(axis=1)
        table = (counts + self.smoothing) / (self.samples + 2 * self.smoothing)

        self._cache[key] = table
        return table

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        table = self.mention_table(task, transcript)
        stated = literal_content(self.backend, task, [message.text for message in messages])
        present = np.log(table)[None, :, :]
        absent = np.log1p(-table)[None, :, :]
        return np.where(stated[:, None, :], present, absent).sum(axis=2)
