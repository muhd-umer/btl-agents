from __future__ import annotations

import math

import numpy as np
import pytest

from btl.env.tasks import (
    argmax_with_margin,
    generate_task,
    hidden_profile_holds,
    uninformed_decision,
)


def tasks(count: int = 20, **kwargs):
    rng = np.random.default_rng(0)
    return [generate_task(rng, **kwargs) for _ in range(count)]


def test_generated_tasks_satisfy_the_hidden_profile_conditions():
    for task in tasks():
        assert hidden_profile_holds(task, task.briefings, margin=1.0)


def test_shared_facts_alone_point_at_the_wrong_option():
    for task in tasks():
        public = argmax_with_margin(task.effects[task.shared_mask()].sum(0), 1.0)
        assert public is not None
        assert public != task.best_option


def test_every_fact_is_a_distinct_observation():
    """No two facts in a pool may be near-paraphrases, which is what invites misattribution."""
    for task in tasks():
        texts = [fact.text for fact in task.facts]
        assert len(set(texts)) == len(texts)


def test_no_agent_can_decide_alone():
    for task in tasks():
        for briefing in task.briefings:
            mask = task.shared_mask()
            mask[list(task.hypotheses[briefing])] = True
            assert (
                argmax_with_margin(task.effects[mask].sum(0), 1.0) != task.best_option
            )


def test_averaging_over_the_prior_never_reaches_the_best_option():
    for task in tasks():
        assert all(choice != task.best_option for choice in uninformed_decision(task))


def test_comparative_observations_move_two_finalists_at_once():
    seen = False
    for task in tasks():
        for fact in task.facts:
            nonzero = [e for e in fact.effects if e != 0.0]
            assert len(nonzero) <= 2
            seen |= len(nonzero) == 2
    assert seen


def test_pooling_every_briefing_recovers_the_best_option():
    for task in tasks():
        mask = task.shared_mask()
        for briefing in task.briefings:
            mask[list(task.hypotheses[briefing])] = True
        assert argmax_with_margin(task.effects[mask].sum(0), 1.0) == task.best_option


@pytest.mark.parametrize("sizes", [(1, 2), (2, 3), (3,)])
def test_hypothesis_set_is_every_briefing_of_admissible_size(sizes):
    task = tasks(1, briefing_sizes=sizes)[0]
    private = len(task.facts) - len(task.shared)
    assert len(task.hypotheses) == sum(math.comb(private, size) for size in sizes)


def test_hypothesis_masks_match_the_hypothesis_tuples():
    task = tasks(1)[0]
    masks = task.hypothesis_masks()
    for row, hypothesis in enumerate(task.hypotheses):
        assert set(np.flatnonzero(masks[row])) == set(hypothesis)


def test_digest_is_stable_and_distinguishes_instances():
    first, second = tasks(2)
    assert first.digest == first.digest
    assert first.digest != second.digest


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_options": 99},
        {"num_shared": 10, "num_facts": 10},
    ],
)
def test_impossible_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        generate_task(np.random.default_rng(0), **kwargs)


def test_unsatisfiable_margin_raises():
    with pytest.raises(RuntimeError):
        generate_task(np.random.default_rng(0), margin=1e6, max_attempts=50)
