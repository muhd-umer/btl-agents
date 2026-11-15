from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.receivers.base import hypothesis_incidence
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
        stated = stated_facts(
            self.parser.parse(task, [message.text for message in messages])
        )
        holds = hypothesis_incidence(task)
        consistent = ~np.any(stated[:, None, :] & ~holds[None, :, :], axis=2)
        return np.where(consistent, 0.0, -np.inf)
