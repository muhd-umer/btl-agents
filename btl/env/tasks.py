from __future__ import annotations

import itertools

import numpy as np

from btl.types import Fact, Task

SITES = (
    "Harbour Point",
    "Ridgeway",
    "Calder Flats",
    "Northgate",
    "Selby Cross",
    "Ashmoor",
)

ATTRIBUTES: tuple[tuple[str, float], ...] = (
    ("has the shortest haul to the main distribution hub", 3.0),
    ("already has a leased warehouse standing empty", 2.0),
    ("qualifies for a five-year tax abatement", 2.0),
    ("sits directly on the fibre backbone", 2.0),
    ("has rail access in addition to road", 1.0),
    ("has trained warehouse staff available to hire locally", 1.0),
    ("has a unionisation dispute underway", -1.0),
    ("has had two unplanned power outages this quarter", -2.0),
    ("operates under a hard municipal cap on water use", -2.0),
    ("sits inside a designated flood plain", -6.0),
    ("is under a council moratorium on new industrial permits", -6.0),
    ("loses its only access bridge to resurfacing for eighteen months", -6.0),
)

PREAMBLE = (
    "Your team is choosing a single site for the company's new regional depot. "
    "Exactly one option is best once every relevant consideration is on the table."
)


def argmax_with_margin(scores: np.ndarray, margin: float) -> int | None:
    order = np.argsort(scores)[::-1]
    if scores[order[0]] - scores[order[1]] < margin:
        return None
    return int(order[0])


def hidden_profile_holds(task: Task, briefings: tuple[int, ...], margin: float) -> bool:
    """The three conditions that make a profile hidden rather than merely noisy.

    The shared facts alone must point somewhere wrong, the full pool must have a unique best
    option, and no agent may reach that option from the shared facts plus its own briefing.
    Stage 5 reuses this to weight the constrained joint prior, so it takes the briefings as an
    argument rather than reading task.briefings

    Args:
        task: the instance, whose own briefings are ignored
        briefings: one hypothesis index per agent
        margin: minimum score gap an argmax must win by to count as decided

    Returns:
        Whether every condition holds
    """
    effects = task.effects
    shared = task.shared_mask()

    public_choice = argmax_with_margin(effects[shared].sum(0), margin)
    if public_choice is None:
        return False

    pooled = shared.copy()
    for briefing in briefings:
        pooled[list(task.hypotheses[briefing])] = True
    best = argmax_with_margin(effects[pooled].sum(0), margin)
    if best is None or best == public_choice or best != task.best_option:
        return False

    for briefing in briefings:
        solo = shared.copy()
        solo[list(task.hypotheses[briefing])] = True
        if argmax_with_margin(effects[solo].sum(0), margin) == best:
            return False
    return True


def generate_task(
    rng: np.random.Generator,
    num_options: int = 4,
    num_facts: int = 10,
    num_shared: int = 3,
    num_agents: int = 3,
    briefing_sizes: tuple[int, ...] = (1, 2),
    margin: float = 1.0,
    max_attempts: int = 2000,
) -> Task:
    """Rejection-sample a task whose correct option is only visible after pooling.

    Args:
        rng: numpy generator, the only source of randomness
        num_options: K, the number of candidate sites
        num_facts: size of the whole fact pool F
        num_shared: size of the public subset F_0
        num_agents: N
        briefing_sizes: admissible briefing cardinalities, which also define H
        margin: minimum score gap an argmax must win by to count as decided
        max_attempts: attempts before giving up

    Returns:
        A Task satisfying every condition

    Raises:
        ValueError: if the arguments cannot produce a valid pool
        RuntimeError: if no instance is found within max_attempts
    """
    if num_options > len(SITES):
        raise ValueError(
            f"only {len(SITES)} site names available, {num_options} requested"
        )
    if num_facts > num_options * len(ATTRIBUTES):
        raise ValueError(
            "fact pool larger than the number of distinct option-attribute pairs"
        )
    if num_shared >= num_facts:
        raise ValueError("no facts left private after removing the shared subset")

    pairs = [(o, a) for o in range(num_options) for a in range(len(ATTRIBUTES))]

    for _ in range(max_attempts):
        options = tuple(
            SITES[i] for i in rng.choice(len(SITES), size=num_options, replace=False)
        )
        chosen = rng.choice(len(pairs), size=num_facts, replace=False)
        facts = tuple(
            Fact(
                option=pairs[i][0],
                text=f"{options[pairs[i][0]]} {ATTRIBUTES[pairs[i][1]][0]}.",
                value=ATTRIBUTES[pairs[i][1]][1],
            )
            for i in chosen
        )

        shared = tuple(range(num_shared))
        private = list(range(num_shared, num_facts))
        hypotheses = tuple(
            tuple(combo)
            for size in briefing_sizes
            for combo in itertools.combinations(private, size)
        )
        briefings = tuple(
            int(i) for i in rng.choice(len(hypotheses), size=num_agents, replace=True)
        )

        effects = np.zeros((num_facts, num_options))
        for index, fact in enumerate(facts):
            effects[index, fact.option] = fact.value
        pooled = np.zeros(num_facts, dtype=bool)
        pooled[list(shared)] = True
        for briefing in briefings:
            pooled[list(hypotheses[briefing])] = True
        best = argmax_with_margin(effects[pooled].sum(0), margin)
        if best is None:
            continue

        task = Task(
            options=options,
            facts=facts,
            shared=shared,
            hypotheses=hypotheses,
            briefings=briefings,
            best_option=best,
        )
        if hidden_profile_holds(task, briefings, margin):
            return task

    raise RuntimeError(
        f"no hidden-profile instance found in {max_attempts} attempts; loosen the margin"
    )
