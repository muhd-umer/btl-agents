from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from btl.types import Fact, Task

CANDIDATES = ("Priya", "Deniz", "Marcus", "Nadia", "Tomas", "Imani")

PREAMBLE = (
    "Your hiring panel is deciding which finalist to offer the staff engineer role to. "
    "Exactly one is the right call once everything the panel collectively knows is on the table."
)


@dataclass(frozen=True)
class Observation:
    """A thing a panellist might know, with what it should do to the decision.

    Templates name candidates by slot so the same observation can land on anyone, and a task
    never uses a template twice, which is what keeps two facts in the same pool from reading
    as near-paraphrases of each other

    Attributes:
        text: the observation, with {a} and optionally {b} to bind
        primary: effect on candidate a
        secondary: effect on candidate b, for comparative observations
    """

    text: str
    primary: float
    secondary: float = 0.0

    @property
    def comparative(self) -> bool:
        return "{b}" in self.text


OBSERVATIONS: tuple[Observation, ...] = (
    # disqualifying
    Observation("{a}'s referee would not confirm they led the migration their application describes.", -7.0),
    Observation("{a}'s take-home contains a file lifted from a public repository with the header intact.", -7.0),
    Observation("{a} has an unresolved non-compete covering our entire product area.", -6.0),
    Observation("{a} left two comparable roles within a month of starting.", -6.0),
    Observation("Both of the referees {a} listed declined to be contacted.", -6.0),
    # serious
    Observation("{a} could not explain the design decisions in their own take-home submission.", -3.0),
    Observation("{a} has shipped nothing in the last eighteen months.", -3.0),
    Observation("{a} was openly dismissive of the on-call rotation when it came up.", -3.0),
    Observation("{a} would be unavailable for the first two quarters because of a notice period.", -2.0),
    Observation("{a} has never worked anywhere near our traffic volume.", -2.0),
    Observation("{a} declined to say why they left their previous role.", -2.0),
    Observation("{a} needs sponsorship we cannot begin processing until the next quota round.", -2.0),
    # mild
    Observation("{a} spoke about every previous team in flatly negative terms.", -1.0),
    Observation("{a} has only ever worked inside one company.", -1.0),
    Observation("{a} arrived late to the panel and did not acknowledge it.", -1.0),
    # strong
    Observation("{a} wrote the library two of our services already depend on.", 3.0),
    Observation("{a} is the only finalist who has run an incident review at our severity level.", 3.0),
    Observation("{a} rebuilt a release pipeline that took deploys from days down to minutes.", 3.0),
    Observation("{a} has already run a team through the exact migration we are about to start.", 3.0),
    # solid
    Observation("{a}'s take-home handled the failure cases none of the others attempted.", 2.0),
    Observation("{a} has mentored three engineers into senior roles.", 2.0),
    Observation("{a} turned down a better-paid offer because of the problem space here.", 2.0),
    Observation("{a} diagnosed the deliberately broken fixture in under ten minutes.", 2.0),
    # modest
    Observation("{a} was the only candidate to ask what our on-call load actually looks like.", 1.0),
    Observation("{a} came in with questions specific to our architecture.", 1.0),
    Observation("{a} can start immediately.", 1.0),
    Observation("{a} has worked remotely across the time zones this team spans.", 1.0),
    # comparative
    Observation("{a} handled the ambiguous half of the design round noticeably better than {b}.", 2.0, -2.0),
    Observation("Only {a} caught the race condition in the exercise {b} also attempted.", 2.0, -2.0),
    Observation("{b} leaned on {a} throughout the pairing round.", 1.5, -1.5),
    Observation("{a}'s review comments on the shared sample were more actionable than {b}'s.", 1.5, -1.5),
    Observation("{a} scoped the problem before coding; {b} started typing immediately.", 1.5, -1.5),
    # decision-irrelevant, which is what gives a sender something to leave out
    Observation("{a} studied at the same university as two of our staff engineers.", 0.0),
    Observation("{a} mentioned running a woodworking channel at the weekends.", 0.0),
    Observation("{a} asked to move their panel slot to the afternoon.", 0.0),
    Observation("{a} used a tablet rather than a laptop for the design round.", 0.0),
    Observation("{a} has a long commute but is content to relocate.", 0.0),
    Observation("{a} brought printed copies of their own notes.", 0.0),
)


def argmax_with_margin(scores: np.ndarray, margin: float) -> int | None:
    order = np.argsort(scores)[::-1]
    if scores[order[0]] - scores[order[1]] < margin:
        return None
    return int(order[0])


def uninformed_decision(task: Task) -> list[int]:
    """What each panellist would choose having read none of the messages.

    Averaging over the prior is not the same as knowing nothing: it folds in the expected
    contribution of every observation a teammate might hold, which on a small private pool
    already lands on the right finalist most of the time. This is the floor every receiver
    has to beat, so the generator rejects instances where it is already correct

    Args:
        task: the instance

    Returns:
        One option index per panellist
    """
    from btl.inference.posterior import decisions

    flat = {agent: np.exp(task.log_prior) for agent in range(task.num_agents)}
    return decisions(task, flat)


def hidden_profile_holds(task: Task, briefings: tuple[int, ...], margin: float) -> bool:
    """The four conditions that make a profile hidden rather than merely noisy.

    The panel packet alone must point at the wrong finalist, the full set of observations must
    have a unique best one, no panellist may reach it from the packet plus their own notes,
    and no panellist may reach it by averaging over the prior either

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
    return all(choice != best for choice in uninformed_decision(task))


def generate_task(
    rng: np.random.Generator,
    num_options: int = 4,
    num_facts: int = 12,
    num_shared: int = 4,
    num_agents: int = 3,
    briefing_sizes: tuple[int, ...] = (2, 3),
    margin: float = 1.0,
    max_attempts: int = 4000,
) -> Task:
    """Rejection-sample a panel whose right answer is only visible after pooling.

    Each observation template is used at most once, so no two facts in a pool are
    near-paraphrases and a message that names one cannot be confused for naming another

    Args:
        rng: numpy generator, the only source of randomness
        num_options: K, the number of finalists
        num_facts: size of the whole observation pool F
        num_shared: size of the panel packet F_0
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
    if num_options > len(CANDIDATES):
        raise ValueError(f"only {len(CANDIDATES)} candidate names available, {num_options} requested")
    if num_facts > len(OBSERVATIONS):
        raise ValueError(f"only {len(OBSERVATIONS)} observation templates, {num_facts} requested")
    if num_options < 2:
        raise ValueError("comparative observations need at least two finalists")
    if num_shared >= num_facts:
        raise ValueError("no observations left private after removing the panel packet")

    for _ in range(max_attempts):
        options = tuple(CANDIDATES[i] for i in rng.choice(len(CANDIDATES), size=num_options, replace=False))
        chosen = rng.choice(len(OBSERVATIONS), size=num_facts, replace=False)

        facts = []
        for index in chosen:
            template = OBSERVATIONS[index]
            effects = [0.0] * num_options
            if template.comparative:
                a, b = rng.choice(num_options, size=2, replace=False)
                text = template.text.format(a=options[a], b=options[b])
                effects[a], effects[b] = template.primary, template.secondary
            else:
                a = int(rng.integers(num_options))
                text = template.text.format(a=options[a])
                effects[a] = template.primary
            facts.append(Fact(text=text, effects=tuple(effects)))
        facts = tuple(facts)

        shared = tuple(range(num_shared))
        private = list(range(num_shared, num_facts))
        hypotheses = tuple(
            tuple(combo) for size in briefing_sizes for combo in itertools.combinations(private, size)
        )
        briefings = tuple(int(i) for i in rng.choice(len(hypotheses), size=num_agents, replace=True))

        matrix = np.array([fact.effects for fact in facts])
        pooled = np.zeros(num_facts, dtype=bool)
        pooled[list(shared)] = True
        for briefing in briefings:
            pooled[list(hypotheses[briefing])] = True
        best = argmax_with_margin(matrix[pooled].sum(0), margin)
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

    raise RuntimeError(f"no hidden-profile instance found in {max_attempts} attempts; loosen the margin")
