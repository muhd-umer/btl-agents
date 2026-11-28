from __future__ import annotations

import dataclasses
import itertools
import numpy as np

from btl.env.scenes import HIRING
from btl.types import Fact, Scene, Task


def argmax_with_margin(scores: np.ndarray, margin: float) -> int | None:
    order = np.argsort(scores)[::-1]
    if scores[order[0]] - scores[order[1]] < margin:
        return None
    return int(order[0])


def uninformed_decision(task: Task) -> list[int]:
    """What each agent would choose having read none of the messages.

    Averaging over the prior is not the same as knowing nothing: it folds in the expected
    contribution of every fact a teammate might hold, which on a small private pool already
    lands on the right option most of the time. This is the floor every receiver has to beat,
    so the generator rejects instances where it is already correct

    Args:
        task: the instance

    Returns:
        One option index per agent
    """
    from btl.inference.posterior import decisions

    flat = {agent: np.exp(task.log_prior) for agent in range(task.num_agents)}
    return decisions(task, flat)


def hidden_profile_holds(task: Task, briefings: tuple[int, ...], margin: float) -> bool:
    """The four conditions that make a profile hidden rather than merely noisy.

    The shared facts alone must point at the wrong option, the full set must have a unique
    best one, no agent may reach it from the shared facts plus its own briefing, and no agent
    may reach it by averaging over the prior either

    Args:
        task: the instance, whose own briefings are ignored (its best_option is only
            checked when briefings matches task.briefings)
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
    if best is None or best == public_choice:
        return False
    if briefings == task.briefings and best != task.best_option:
        return False

    for briefing in briefings:
        solo = shared.copy()
        solo[list(task.hypotheses[briefing])] = True
        if argmax_with_margin(effects[solo].sum(0), margin) == best:
            return False
    return all(
        choice != best
        for choice in uninformed_decision(dataclasses.replace(task, briefings=briefings))
    )


def generate_task(
    rng: np.random.Generator,
    scene: Scene = HIRING,
    num_options: int = 4,
    num_facts: int = 12,
    num_shared: int = 4,
    num_agents: int = 3,
    briefing_sizes: tuple[int, ...] = (2, 3),
    margin: float = 1.0,
    max_attempts: int = 4000,
) -> Task:
    """Rejection-sample an instance whose right answer is only visible after pooling.

    Each observation template is used at most once, so no two facts in a pool are
    near-paraphrases and a message that names one cannot be confused for naming another

    Args:
        rng: numpy generator, the only source of randomness
        scene: supplies the option labels, the observation pool and the wording; it is stamped
            on the Task so rendering and parsing can never use another scene's voice
        num_options: K, the number of options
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
    if num_options > len(scene.option_names):
        raise ValueError(
            f"scene {scene.name!r} has {len(scene.option_names)} option names, {num_options} requested"
        )
    if num_facts > len(scene.observations):
        raise ValueError(
            f"scene {scene.name!r} has {len(scene.observations)} observations, {num_facts} requested"
        )
    if num_options < 2:
        raise ValueError("comparative observations need at least two options")
    if num_shared >= num_facts:
        raise ValueError("no facts left private after removing the public subset")

    for _ in range(max_attempts):
        options = tuple(
            scene.option_names[i]
            for i in rng.choice(
                len(scene.option_names), size=num_options, replace=False
            )
        )
        chosen = rng.choice(len(scene.observations), size=num_facts, replace=False)

        facts = []
        for index in chosen:
            template = scene.observations[index]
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
            tuple(combo)
            for size in briefing_sizes
            for combo in itertools.combinations(private, size)
        )
        briefings = tuple(
            int(i) for i in rng.choice(len(hypotheses), size=num_agents, replace=True)
        )

        matrix = np.array([fact.effects for fact in facts])
        pooled = np.zeros(num_facts, dtype=bool)
        pooled[list(shared)] = True
        for briefing in briefings:
            pooled[list(hypotheses[briefing])] = True
        best = argmax_with_margin(matrix[pooled].sum(0), margin)
        if best is None:
            continue

        task = Task(
            scene=scene,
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
