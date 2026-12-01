from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.types import Generation, Task


def _eos_token_id(tokenizer) -> int | None:
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        return int(eos[0]) if eos else None
    return int(eos) if eos is not None else None


def retokenize_span(tokenizer, message: Generation) -> list[int]:
    """Encode message text with the decoder's tokenizer, keeping EOS on natural stops."""
    ids = list(tokenizer.encode(message.text, add_special_tokens=False))
    eos = _eos_token_id(tokenizer)
    if (
        message.finish_reason == "stop"
        and eos is not None
        and (not ids or ids[-1] != eos)
    ):
        ids.append(eos)
    if not ids:
        raise ValueError("retokenizing message text produced an empty token span")
    return ids


class ExactDecoder:
    """O = pi_theta(m | c, h, w): teacher-forced likelihood under a language model.

    Exact only while the decoder shares the sender's weights, prompt and sampling settings;
    in matched mode messages are scored from their generated token ids rather than re-tokenized
    text, since the two can differ at a byte-pair boundary. Set `retokenize=True` for a
    mismatched receiver that does not share the sender's tokenizer
    """

    name = "exact_decoder"

    def __init__(
        self,
        backend: LMBackend,
        retokenize: bool = False,
        budget: int | None = None,
    ) -> None:
        self.backend = backend
        self.retokenize = retokenize
        self.budget = budget

    def _span_ids(self, tokenizer, message: Generation) -> list[int]:
        if not self.retokenize:
            return list(message.token_ids)
        return retokenize_span(tokenizer, message)

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        if not messages:
            return np.empty((0, len(task.hypotheses)), dtype=float)
        tokenizer = self.backend.tokenizer()
        per_hypothesis = [
            sender_prefix_ids(
                tokenizer, task, task.hypothesis_text(h), transcript, budget=self.budget
            )
            for h in range(len(task.hypotheses))
        ]

        prefixes, spans = [], []
        for message in messages:
            span = self._span_ids(tokenizer, message)
            for prefix in per_hypothesis:
                prefixes.append(prefix)
                spans.append(span)

        scores = self.backend.score(prefixes, spans)
        return np.asarray(scores).reshape(len(messages), len(task.hypotheses))
