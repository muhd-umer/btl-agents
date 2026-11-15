from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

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


@dataclass(frozen=True)
class Fact:
    option: int
    attribute: int

    def render(self, options: tuple[str, ...]) -> str:
        return f"{options[self.option]} {ATTRIBUTES[self.attribute][0]}."


@dataclass(frozen=True)
class Task:
    """One hidden-profile instance: a fact pool, a public subset, and private briefings.

    Every agent draws its briefing independently from the same hypothesis set, so the joint
    prior factorizes and the posterior of Eq. 1 is a product of per-agent terms
    """

    options: tuple[str, ...]
    facts: tuple[Fact, ...]
    effects: np.ndarray
    shared: tuple[int, ...]
    hypotheses: tuple[tuple[int, ...], ...]
    log_prior: np.ndarray
    briefings: tuple[int, ...]
    best_option: int

    @property
    def num_agents(self) -> int:
        return len(self.briefings)

    @property
    def num_options(self) -> int:
        return len(self.options)

    def fact_text(self, index: int) -> str:
        return self.facts[index].render(self.options)

    def hypothesis_text(self, index: int) -> list[str]:
        return [self.fact_text(f) for f in self.hypotheses[index]]

    def hypothesis_masks(self) -> np.ndarray:
        """Boolean (|H|, |F|) incidence matrix used to union fact sets without python loops.

        Returns:
            An array whose row h is True at every fact index that hypothesis h contains
        """
        masks = np.zeros((len(self.hypotheses), len(self.facts)), dtype=bool)
        for row, hypothesis in enumerate(self.hypotheses):
            masks[row, list(hypothesis)] = True
        return masks

    def option_scores(self, fact_mask: np.ndarray) -> np.ndarray:
        return fact_mask.astype(np.float64) @ self.effects


def _argmax_with_margin(scores: np.ndarray, margin: float) -> int | None:
    order = np.argsort(scores)[::-1]
    if scores[order[0]] - scores[order[1]] < margin:
        return None
    return int(order[0])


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

    Three conditions are enforced: the shared facts alone point at a wrong option, the full
    fact pool has a unique best option, and no agent can reach it from the shared facts plus
    its own briefing. The third is what makes the profile hidden rather than merely noisy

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
        raise ValueError(f"only {len(SITES)} site names available, {num_options} requested")
    if num_facts > num_options * len(ATTRIBUTES):
        raise ValueError("fact pool larger than the number of distinct option-attribute pairs")
    if num_shared >= num_facts:
        raise ValueError("no facts left private after removing the shared subset")

    pairs = [(o, a) for o in range(num_options) for a in range(len(ATTRIBUTES))]

    for _ in range(max_attempts):
        options = tuple(SITES[i] for i in rng.choice(len(SITES), size=num_options, replace=False))
        chosen = rng.choice(len(pairs), size=num_facts, replace=False)
        facts = tuple(Fact(*pairs[i]) for i in chosen)

        effects = np.zeros((num_facts, num_options))
        for index, fact in enumerate(facts):
            effects[index, fact.option] = ATTRIBUTES[fact.attribute][1]

        shared = tuple(range(num_shared))
        private = list(range(num_shared, num_facts))
        hypotheses = tuple(
            tuple(combo) for size in briefing_sizes for combo in itertools.combinations(private, size)
        )
        briefings = tuple(int(i) for i in rng.choice(len(hypotheses), size=num_agents, replace=True))

        shared_mask = np.zeros(num_facts, dtype=bool)
        shared_mask[list(shared)] = True
        public_choice = _argmax_with_margin(effects[shared_mask].sum(0), margin)
        if public_choice is None:
            continue

        pooled_mask = shared_mask.copy()
        for briefing in briefings:
            pooled_mask[list(hypotheses[briefing])] = True
        best = _argmax_with_margin(effects[pooled_mask].sum(0), margin)
        if best is None or best == public_choice:
            continue

        solo = False
        for briefing in briefings:
            mask = shared_mask.copy()
            mask[list(hypotheses[briefing])] = True
            if _argmax_with_margin(effects[mask].sum(0), margin) == best:
                solo = True
                break
        if solo:
            continue

        return Task(
            options=options,
            facts=facts,
            effects=effects,
            shared=shared,
            hypotheses=hypotheses,
            log_prior=np.full(len(hypotheses), -np.log(len(hypotheses))),
            briefings=briefings,
            best_option=best,
        )

    raise RuntimeError(f"no hidden-profile instance found in {max_attempts} attempts; loosen the margin")
