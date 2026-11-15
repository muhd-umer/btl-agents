from __future__ import annotations

import numpy as np
import pytest

from btl.controls import batch_composition_drift
from btl.env.dialogue import draw_estimator_samples

pytestmark = pytest.mark.gpu

TOLERANCE = 0.01


@pytest.fixture(scope="module")
def drift(backend, task):
    draw = draw_estimator_samples(
        backend,
        task,
        task_index=0,
        rng=np.random.default_rng(0),
        samples=1,
        max_tokens=24,
    )[0]
    return batch_composition_drift(backend, task, draw.generation.token_ids)


def test_repeating_an_identical_call_is_stable(drift):
    assert drift["repeat_drift"] < TOLERANCE


def test_hypothesis_differences_survive_a_changed_batch_composition(drift):
    """Only differences between hypotheses reach the posterior, so only they have to hold."""
    assert drift["single_call_drift"] < TOLERANCE


def test_batch_invariance_must_be_requested_before_vllm_is_imported():
    import vllm  # noqa: F401

    from btl.lm.backend import enable_batch_invariance

    with pytest.raises(RuntimeError, match="already imported"):
        enable_batch_invariance()
