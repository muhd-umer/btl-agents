from __future__ import annotations

import itertools

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.inference.posterior import (
    DegeneratePosterior,
    agent_posterior,
    decide,
    decision_regret,
    decisions,
    decisions_with_probs,
    normalize,
    team_decision_metrics,
    true_option_scores,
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
        winners = np.flatnonzero(scores == scores.max())
        mass[winners] += weight / len(winners)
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


def test_the_uninformed_floor_is_zero_and_the_oracle_is_perfect():
    rng = np.random.default_rng(2)
    prior_hits = oracle_hits = total = 0
    for _ in range(30):
        task = generate_task(rng)
        flat = {i: np.exp(task.log_prior) for i in range(task.num_agents)}
        prior_hits += sum(o == task.best_option for o in decisions(task, flat))
        oracle_hits += sum(
            o == task.best_option for o in decisions(task, point_mass(task))
        )
        total += task.num_agents

    assert oracle_hits == total
    assert prior_hits == 0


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


def test_decide_splits_option_score_ties_uniformly():
    from btl.env.scenes import HIRING
    from btl.types import Fact

    # Hypothesis 0 ties options 0 and 1 at +1.0; hypothesis 1 gives option 1 a strict win (+2.0).
    # With uniform tie-splitting, mass is (0.25, 0.75, 0.0); biased argmax would give (0.5, 0.5, 0.0)
    # and pick option 0.
    task = Task(
        scene=HIRING,
        options=("A", "B", "C"),
        facts=(
            Fact("shared", (0.0, 0.0, 0.0)),
            Fact("tie_ab", (1.0, 1.0, 0.0)),
            Fact("win_b", (0.0, 2.0, 0.0)),
        ),
        shared=(0,),
        hypotheses=((1,), (2,)),
        briefings=(0, 0),
        best_option=1,
    )
    chosen, mass = decide(task, listener=0, posteriors={1: np.array([0.5, 0.5])})
    np.testing.assert_allclose(mass, [0.25, 0.75, 0.0])
    assert chosen == 1


def test_decisions_with_probs_regret_and_team_metrics():
    from btl.env.scenes import HIRING
    from btl.types import Fact

    task = Task(
        scene=HIRING,
        options=("A", "B", "C"),
        facts=(
            Fact("shared", (0.0, 1.0, -1.0)),
            Fact("f1", (1.0, 0.0, 0.0)),
            Fact("f2", (2.0, 0.0, 0.0)),
            Fact("f3", (0.0, 0.0, 0.0)),
        ),
        shared=(0,),
        hypotheses=((1,), (2,), (3,)),
        briefings=(0, 1, 2),
        best_option=0,
    )
    scores = true_option_scores(task)
    np.testing.assert_allclose(scores, [3.0, 1.0, -1.0])
    assert decision_regret(task, 0) == pytest.approx(0.0)
    assert decision_regret(task, 1) == pytest.approx(2.0)
    assert decision_regret(task, 2) == pytest.approx(4.0)

    truth = point_mass(task)
    chosen, probs = decisions_with_probs(task, truth)
    assert chosen == [0, 0, 0]
    for mass in probs:
        np.testing.assert_allclose(mass, [1.0, 0.0, 0.0])

    oracle_metrics = team_decision_metrics(task, chosen, probs)
    assert oracle_metrics == {
        "accuracy": 1.0,
        "unanimous_correct": True,
        "majority_correct": True,
        "mean_p_best": 1.0,
        "mean_regret": 0.0,
    }

    mixed = team_decision_metrics(
        task,
        [0, 0, 2],
        [
            np.array([0.9, 0.1, 0.0]),
            np.array([0.6, 0.4, 0.0]),
            np.array([0.3, 0.2, 0.5]),
        ],
    )
    assert mixed["accuracy"] == pytest.approx(2.0 / 3.0)
    assert mixed["unanimous_correct"] is False
    assert mixed["majority_correct"] is True
    assert mixed["mean_p_best"] == pytest.approx(0.6)
    assert mixed["mean_regret"] == pytest.approx(4.0 / 3.0)

    minority = team_decision_metrics(
        task,
        [0, 1, 2],
        [np.array([0.5, 0.5, 0.0])] * 3,
    )
    assert minority["unanimous_correct"] is False
    assert minority["majority_correct"] is False
    assert minority["mean_regret"] == pytest.approx(2.0)

    with pytest.raises(ValueError, match="expected 3"):
        team_decision_metrics(task, [0, 1], probs)
