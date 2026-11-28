from __future__ import annotations

import sys

import numpy as np
import pytest

from btl.controls import batch_invariance_err
from btl.env.dialogue import draw_estimator_samples

pytestmark = pytest.mark.gpu

TOLERANCE = 0.01


@pytest.fixture(scope="module")
def invariance(backend, task):
    draw = draw_estimator_samples(
        backend,
        task,
        task_index=0,
        rng=np.random.default_rng(0),
        samples=1,
        max_tokens=24,
    )[0]
    return batch_invariance_err(backend, task, draw.generation.token_ids)


def test_repeating_an_identical_call_is_stable(invariance):
    assert invariance["repeat_rel_err"] < TOLERANCE


def test_hypothesis_differences_survive_a_changed_batch_composition(invariance):
    """Only differences between hypotheses reach the posterior, so only they have to hold."""
    assert invariance["single_rel_err"] < TOLERANCE


def test_batch_invariance_must_be_requested_before_vllm_is_imported(monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setitem(sys.modules, "vllm", object())

    from btl.lm.backend import enable_batch_invariance

    with pytest.raises(RuntimeError, match="already imported"):
        enable_batch_invariance()


def test_enable_batch_invariance_is_idempotent_when_already_enabled(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setitem(sys.modules, "vllm", object())

    from btl.lm.backend import enable_batch_invariance

    enable_batch_invariance()
