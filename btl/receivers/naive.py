from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.receivers.base import fact_matrix
from btl.receivers.parse import Parser, stated_facts
from btl.types import Generation, Task


class NaiveLiteral:
    """O = p(the message states no fact the briefing lacks).

    The assumption is the hidden-profile premise itself: a sender cannot state a fact it was
    never given. Facts the briefing does contain say nothing, since this receiver models no
    rate at which a sender mentions what it holds; that is what separates it from the
    pragmatic one, and why the constraint stays 0/1 rather than softening into a probability.
    The cut is the parser's own argmax, as for every other field
    """

    name = "naive_literal"

    def __init__(self, parser: Parser) -> None:
        self.parser = parser

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        if not messages:
            return np.empty((0, len(task.hypotheses)), dtype=float)
        contains = fact_matrix(task)
        texts = [message.text for message in messages]
        stated = stated_facts(
            self.parser.parse(task, texts), num_facts=contains.shape[1]
        )
        consistent = ~np.any(stated[:, None, :] & ~contains[None, :, :], axis=2)
        return np.where(consistent, 0.0, -np.inf)
