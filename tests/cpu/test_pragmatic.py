from __future__ import annotations

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.receivers.base import fact_matrix
from btl.receivers.parse import STANCES, private_facts
from btl.receivers.pragmatic import fit

SAMPLES = 32
P_IN, P_OUT = 0.70, 0.05


@pytest.fixture(scope="module")
def drawn():
    """Simulated draws in the hypothesis-major order fit expects."""
    task = generate_task(np.random.default_rng(0))
    rng = np.random.default_rng(1)
    contains = fact_matrix(task)
    per_draw = np.repeat(contains, SAMPLES, axis=0)

    stated = np.where(per_draw, rng.random(per_draw.shape) < P_IN, rng.random(per_draw.shape) < P_OUT)
    recommendation = rng.integers(0, task.num_options + 1, len(per_draw))
    stance = rng.integers(0, len(STANCES), (len(per_draw), task.num_options))
    return task, contains, stated, recommendation, stance


def test_tables_have_one_row_per_hypothesis_and_normalize(drawn):
    task, _, stated, recommendation, stance = drawn
    fitted = fit(stated, recommendation, stance, task, SAMPLES, 0.5)

    hypotheses, options = len(task.hypotheses), task.num_options
    assert fitted.mention.shape == (hypotheses, len(private_facts(task)))
    assert fitted.recommendation.shape == (hypotheses, options + 1)
    assert fitted.stance.shape == (hypotheses, options, len(STANCES))
    np.testing.assert_allclose(fitted.recommendation.sum(axis=1), 1.0)
    np.testing.assert_allclose(fitted.stance.sum(axis=-1), 1.0)


def test_mention_rates_follow_whether_the_sender_was_briefed(drawn):
    task, contains, stated, recommendation, stance = drawn
    fitted = fit(stated, recommendation, stance, task, SAMPLES, 0.5)

    assert fitted.mention[contains].mean() == pytest.approx(P_IN, abs=0.05)
    assert fitted.mention[~contains].mean() == pytest.approx(P_OUT, abs=0.05)
    assert fitted.mention[contains].min() > fitted.mention[~contains].max()


def test_smoothing_keeps_every_cell_off_the_boundary(drawn):
    """A zero cell would let one unexpected message rule a hypothesis out entirely."""
    task, _, stated, recommendation, stance = drawn
    fitted = fit(stated, recommendation, stance, task, SAMPLES, 0.5)

    for table in (fitted.mention, fitted.recommendation, fitted.stance):
        assert table.min() > 0.0
        assert table.max() < 1.0


def test_counts_are_read_in_hypothesis_major_order(drawn):
    """A reshape that transposed the draws would silently mix hypotheses together."""
    task, contains, _, recommendation, stance = drawn
    only_first = np.zeros((len(task.hypotheses) * SAMPLES, contains.shape[1]), dtype=bool)
    only_first[:SAMPLES, 0] = True

    fitted = fit(only_first, recommendation, stance, task, SAMPLES, 0.5)
    assert fitted.mention[0, 0] > 0.9
    assert fitted.mention[1:, 0].max() < 0.1
