from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from btl.receivers.parse import private_facts
from btl.types import Generation, Task


class Receiver(Protocol):
    """An observation model O(m | h, w).

    The three receivers differ only here, so every accuracy difference between them comes
    from O alone. They also consume different parts of the message: the naive receiver reads
    only the facts a message states, while the pragmatic receiver reads all of the literal
    content including what went unsaid
    """

    name: str

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray: ...


def hypothesis_incidence(task: Task) -> np.ndarray:
    """Boolean (|H|, |P|) matrix of which private facts each hypothesis contains.

    Args:
        task: the instance

    Returns:
        Row h is True at every private-pool position held by hypothesis h
    """
    pool = private_facts(task)
    position = {fact: index for index, fact in enumerate(pool)}
    holds = np.zeros((len(task.hypotheses), len(pool)), dtype=bool)
    for row, hypothesis in enumerate(task.hypotheses):
        for fact in hypothesis:
            holds[row, position[fact]] = True
    return holds
