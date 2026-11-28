from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.receivers.base import fact_matrix
from btl.receivers.parse import Parser, stated_facts
from btl.types import Generation, Task


class NaiveLiteral:
    """O = 1 iff the briefing contains every fact the message states."""

    name = "naive_literal"

    def __init__(self, parser: Parser) -> None:
        self.parser = parser

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        if not messages:
            return np.empty((0, len(task.hypotheses)), dtype=float)
        contains = fact_matrix(task)
        stated = stated_facts(
            self.parser.parse(task, [message.text for message in messages]),
            num_facts=contains.shape[1],
        )
        consistent = ~np.any(stated[:, None, :] & ~contains[None, :, :], axis=2)
        return np.where(consistent, 0.0, -np.inf)
