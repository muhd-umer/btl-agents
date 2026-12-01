from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from btl.controls import replay_err
from btl.env.dialogue import draw_estimator_samples, run_dialogue, validate_prompts

pytestmark = pytest.mark.gpu

TOLERANCE = 0.01


def test_scoring_reproduces_the_logprob_the_sender_reported(backend, task):
    """The decoder recomputes in one prefill what the sender accumulated token by token."""
    draws = draw_estimator_samples(
        backend,
        task,
        task_index=0,
        rng=np.random.default_rng(0),
        samples=4,
        max_tokens=24,
    )
    errors = replay_err(backend, task, draws)
    assert np.abs(errors).max() < TOLERANCE


def test_replay_holds_for_dialogue_turns_with_history(backend, task):
    draws = run_dialogue(backend, task, task_index=0, rounds=1, max_tokens=24)
    assert any(d.index > 0 for d in draws)
    assert np.abs(replay_err(backend, task, draws)).max() < TOLERANCE


def test_saved_prompts_still_render_identically(backend, task):
    draws = draw_estimator_samples(
        backend,
        task,
        task_index=0,
        rng=np.random.default_rng(1),
        samples=2,
        max_tokens=16,
    )
    validate_prompts(backend.tokenizer(), task, draws)


def test_a_changed_scene_is_detected(backend, task):
    """Editing the scene between sampling and scoring must not pass unnoticed."""
    draws = draw_estimator_samples(
        backend,
        task,
        task_index=0,
        rng=np.random.default_rng(2),
        samples=1,
        max_tokens=16,
    )
    edited = replace(
        task,
        scene=replace(
            task.scene, sender_instruction=task.scene.sender_instruction + " Be brief."
        ),
    )
    with pytest.raises(RuntimeError, match="changed between sampling and scoring"):
        validate_prompts(backend.tokenizer(), edited, draws)
