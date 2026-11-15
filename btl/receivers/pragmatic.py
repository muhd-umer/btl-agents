from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.receivers.parse import literal_content
from btl.seeding import derive_seed
from btl.types import Generation, Task


class PragmaticLiteral:
    """O = p(l | h, w) for the literal content l = L(m), estimated by sampling the sender.

    The full distribution over l lives in a space of size 2^|P|, which S samples cannot fill,
    so mention of each fact is modelled as conditionally independent given h. The estimate
    therefore reads omissions, which the naive receiver cannot, but not correlations between
    which facts get mentioned together. Stage 4 replaces this single model with a family of
    candidate q(l | h) selected on held-out likelihood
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
        self._cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}

    def mention_table(self, task: Task, transcript: Sequence[str]) -> np.ndarray:
        """Estimate p(l_f = 1 | h, w) for every hypothesis and private fact.

        Args:
            task: the instance
            transcript: the dialogue so far, which the sender conditions on

        Returns:
            A (|H|, |P|) array of mention probabilities
        """
        key = (task.digest, tuple(transcript))
        if key in self._cache:
            return self._cache[key]

        tokenizer = self.backend.tokenizer()
        prompts, seeds = [], []
        for h in range(len(task.hypotheses)):
            prefix = sender_prefix_ids(
                tokenizer, task, task.hypothesis_text(h), transcript
            )
            for draw in range(self.samples):
                prompts.append(prefix)
                seeds.append(derive_seed(self.seed, "pragmatic", task.digest, h, draw))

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
        stated = literal_content(
            self.backend, task, [message.text for message in messages]
        )
        present = np.log(table)[None, :, :]
        absent = np.log1p(-table)[None, :, :]
        return np.where(stated[:, None, :], present, absent).sum(axis=2)
