from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.types import Generation, Task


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
