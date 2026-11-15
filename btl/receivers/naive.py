from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.lm.backend import LMBackend
from btl.receivers.base import hypothesis_incidence
from btl.receivers.parse import literal_content
from btl.types import Generation, Task


class NaiveLiteral:
    """O = 1 iff the briefing contains every fact the message states.

    This is what a team of plain LLM agents does: take the stated facts at face value and
    read nothing into what was left out. The strict zero makes it brittle, since one
    misstated fact rules out every hypothesis; Stage 4 replaces this with a noisy variant and
    keeps the strict model only as a collapse-rate diagnostic
    """

    name = "naive_literal"

    def __init__(self, backend: LMBackend) -> None:
        self.backend = backend

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        stated = literal_content(
            self.backend, task, [message.text for message in messages]
        )
        holds = hypothesis_incidence(task)
        consistent = ~np.any(stated[:, None, :] & ~holds[None, :, :], axis=2)
        return np.where(consistent, 0.0, -np.inf)
