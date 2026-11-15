from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from btl.types import Task

STANCES = ("against", "neutral", "for")
NO_RECOMMENDATION = -1


@dataclass(frozen=True)
class Literal:
    """What a message says on its face, with nothing read between the lines.

    Attributes:
        facts: one flag per private-pool fact, True where the message states it
        recommendation: index of the option the message advocates, or NO_RECOMMENDATION
        stances: index into STANCES for each option
    """

    facts: tuple[bool, ...]
    recommendation: int
    stances: tuple[int, ...]


class Parser(Protocol):
    name: str

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]: ...


def private_facts(task: Task) -> tuple[int, ...]:
    """Fact indices a briefing can contain, which is what the literal content has to resolve.

    Restating a public fact says nothing about h, so F_0 is excluded from the literal space

    Args:
        task: the instance

    Returns:
        Fact indices outside F_0, in pool order
    """
    shared = set(task.shared)
    return tuple(index for index in range(len(task.facts)) if index not in shared)


def stated_facts(literals: Sequence[Literal]) -> np.ndarray:
    """The fact-mention part of the literal content, which is all the naive receiver reads.

    Args:
        literals: parsed messages

    Returns:
        A boolean (len(literals), |P|) array
    """
    return np.array([literal.facts for literal in literals], dtype=bool)


def literal_codes(literals: Sequence[Literal]) -> np.ndarray:
    """Every literal field as one integer-coded row, for fitting q(l | h).

    Args:
        literals: parsed messages

    Returns:
        An integer (len(literals), |P| + 1 + K) array: fact flags, recommendation, stances
    """
    return np.array(
        [
            [*map(int, literal.facts), literal.recommendation, *literal.stances]
            for literal in literals
        ],
        dtype=int,
    )


def validate(literal: Literal, task: Task) -> Literal:
    """Reject a parse that cannot describe this task.

    Args:
        literal: a candidate parse
        task: the instance

    Returns:
        The literal unchanged

    Raises:
        ValueError: on a wrong field length or an out-of-range option index
    """
    if len(literal.facts) != len(private_facts(task)):
        raise ValueError(
            f"parse has {len(literal.facts)} fact flags, task has {len(private_facts(task))}"
        )
    if len(literal.stances) != task.num_options:
        raise ValueError(
            f"parse has {len(literal.stances)} stances, task has {task.num_options} options"
        )
    if (
        literal.recommendation != NO_RECOMMENDATION
        and not 0 <= literal.recommendation < task.num_options
    ):
        raise ValueError(
            f"parse recommends option {literal.recommendation}, out of range"
        )
    if any(not 0 <= stance < len(STANCES) for stance in literal.stances):
        raise ValueError(f"parse has a stance outside {STANCES}")
    return literal
