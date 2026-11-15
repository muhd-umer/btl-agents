from __future__ import annotations

import itertools

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.inference.posterior import (
    DegeneratePosterior,
    agent_posterior,
    decide,
    decisions,
    normalize,
)
from btl.types import Task


def brute_force(
    task: Task, listener: int, posteriors: dict[int, np.ndarray]
) -> np.ndarray:
    """Readable reference for decide(), written as nested loops over joint assignments."""
    others = [i for i in range(task.num_agents) if i != listener]
    mass = np.zeros(task.num_options)
    for combo in itertools.product(range(len(task.hypotheses)), repeat=len(others)):
        facts = set(task.shared) | set(task.hypotheses[task.briefings[listener]])
        weight = 1.0
        for agent, hypothesis in zip(others, combo):
            facts |= set(task.hypotheses[hypothesis])
            weight *= posteriors[agent][hypothesis]
        scores = task.effects[sorted(facts)].sum(0)
        mass[int(np.argmax(scores))] += weight
    return mass


def point_mass(task: Task) -> dict[int, np.ndarray]:
    identity = np.eye(len(task.hypotheses))
    return {i: identity[task.briefings[i]] for i in range(task.num_agents)}


def test_decide_matches_brute_force_enumeration():
    rng = np.random.default_rng(0)
    task = generate_task(rng, num_agents=3)
    posteriors = {}
    for agent in range(task.num_agents):
        weights = rng.random(len(task.hypotheses))
        posteriors[agent] = weights / weights.sum()

    for listener in range(task.num_agents):
        others = {i: v for i, v in posteriors.items() if i != listener}
        _, mass = decide(task, listener, others)
        np.testing.assert_allclose(
            mass, brute_force(task, listener, others), rtol=1e-12, atol=1e-12
        )


def test_a_posterior_concentrated_on_the_truth_recovers_the_best_option():
    rng = np.random.default_rng(1)
    for _ in range(10):
        task = generate_task(rng)
        truth = point_mass(task)
        for listener in range(task.num_agents):
            chosen, _ = decide(
                task, listener, {i: v for i, v in truth.items() if i != listener}
            )
            assert chosen == task.best_option


def test_the_prior_alone_is_well_short_of_the_oracle():
    """The uninformed floor is not chance.

    The generator only forbids a point belief -- shared facts plus one agent's own briefing --
    from reaching the best option. Averaging over the uniform prior already injects the
    expected pull of the dealbreakers sitting in the private pool, so a receiver that recovers
    nothing is still right well above 1/K. Accuracy has to be read against this floor
    """
    rng = np.random.default_rng(2)
    prior_hits = oracle_hits = total = 0
    for _ in range(50):
        task = generate_task(rng)
        flat = {i: np.exp(task.log_prior) for i in range(task.num_agents)}
        truth = point_mass(task)
        prior_hits += sum(o == task.best_option for o in decisions(task, flat))
        oracle_hits += sum(o == task.best_option for o in decisions(task, truth))
        total += task.num_agents

    assert oracle_hits == total
    assert 1 / task.num_options < prior_hits / total < 0.6


def test_missing_teammate_posterior_raises():
    task = generate_task(np.random.default_rng(0))
    with pytest.raises(ValueError, match="no posterior supplied"):
        decide(task, 0, {1: np.exp(task.log_prior)})


def test_enumeration_cap_raises():
    task = generate_task(np.random.default_rng(0))
    others = {i: np.exp(task.log_prior) for i in range(1, task.num_agents)}
    with pytest.raises(ValueError, match="exceeds"):
        decide(task, 0, others, max_combinations=10)


def test_flat_likelihood_leaves_the_prior_unchanged():
    task = generate_task(np.random.default_rng(0))
    posterior = agent_posterior(task.log_prior, np.zeros((1, len(task.hypotheses))))
    np.testing.assert_allclose(posterior, np.exp(task.log_prior))


def test_ruling_everything_out_raises():
    with pytest.raises(DegeneratePosterior):
        normalize(np.full(5, -np.inf))


def test_normalize_survives_a_single_surviving_hypothesis():
    weights = np.full(5, -np.inf)
    weights[2] = -3.0
    np.testing.assert_allclose(normalize(weights), [0, 0, 1, 0, 0])
