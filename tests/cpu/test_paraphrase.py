from __future__ import annotations

import warnings

import numpy as np
import pytest

from btl.paraphrase import (
    FLAT_PROMPT,
    FLUENT_PROMPT,
    literal_agreement,
    paraphrase,
    regression_to_mean,
    token_jaccard_distance,
)
from btl.receivers.parse import Literal
from btl.types import Generation


def generation(token_ids: tuple[int, ...]) -> Generation:
    return Generation(
        token_ids=token_ids,
        text="",
        finish_reason="stop",
        cumulative_logprob=0.0,
    )


def test_regression_to_mean_recovers_a_linear_relationship():
    original = np.array(
        [
            [-10.0, -6.0, -2.0],
            [-8.0, -4.0, 0.0],
        ]
    )
    # delta[0] = -0.5 * x - 6.0 (mean -3.0), delta[1] = -0.5 * x - 2.0 (mean 0.0)
    rewritten = np.array(
        [
            [-11.0, -9.0, -7.0],
            [-6.0, -4.0, -2.0],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trend = regression_to_mean(original, rewritten)

    assert trend["mean_shift"] == pytest.approx(-1.5)
    assert trend["slope"] == pytest.approx(-0.5)
    assert trend["correlation"] == pytest.approx(-1.0)


def test_regression_to_mean_handles_unchanged_rewrite_rows_without_nan_or_warnings():
    original = np.array(
        [
            [-10.0, -6.0, -2.0],
            [-8.0, -4.0, -1.0],
        ]
    )
    # row 0 has slope -0.5 and correlation -1.0; row 1 is unchanged, so it admits no fit and
    # is dropped from both averages rather than contributing a zero to the slope alone
    rewritten = np.array(
        [
            [-11.0, -9.0, -7.0],
            [-8.0, -4.0, -1.0],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trend = regression_to_mean(original, rewritten)

    assert all(np.isfinite(value) for value in trend.values())
    assert trend["mean_shift"] == pytest.approx(-1.5)
    assert trend["slope"] == pytest.approx(-0.5)
    assert trend["correlation"] == pytest.approx(-1.0)


def test_regression_to_mean_returns_zeros_when_every_rewrite_is_unchanged():
    original = np.array(
        [
            [-10.0, -6.0, -2.0],
            [-8.0, -4.0, -1.0],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trend = regression_to_mean(original, original.copy())

    assert trend == {
        "mean_shift": 0.0,
        "slope": 0.0,
        "correlation": 0.0,
    }


def test_regression_to_mean_handles_constant_original_rows():
    original = np.array([[0.1, 0.1, 0.1]])
    rewritten = np.array([[-0.9, -1.9, -2.9]])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trend = regression_to_mean(original, rewritten)

    assert all(np.isfinite(value) for value in trend.values())
    assert trend["mean_shift"] == pytest.approx(-2.0)
    assert trend["slope"] == 0.0
    assert trend["correlation"] == 0.0


def test_token_jaccard_distance_measures_token_set_overlap():
    assert token_jaccard_distance(generation((1, 2, 3)), generation((1, 2, 3))) == 0.0
    assert token_jaccard_distance(generation((1, 2)), generation((3, 4))) == 1.0
    # Order and duplicates are ignored: sets are {1, 2, 3} and {2, 3, 4}.
    assert token_jaccard_distance(
        generation((1, 2, 2, 3)), generation((4, 3, 2, 2))
    ) == pytest.approx(0.5)


def test_literal_agreement_compares_fields_and_their_conjunction():
    before = [
        Literal(facts=(True, False), recommendation=0, stances=(2, 0, 1)),
        Literal(facts=(False, True), recommendation=1, stances=(1, 2, 0)),
        Literal(facts=(True, True), recommendation=-1, stances=(1, 1, 1)),
        Literal(facts=(False, False), recommendation=2, stances=(0, 1, 2)),
    ]
    after = [
        Literal(facts=(True, False), recommendation=0, stances=(2, 0, 1)),
        Literal(facts=(True, True), recommendation=1, stances=(1, 2, 0)),
        Literal(facts=(True, True), recommendation=0, stances=(1, 1, 1)),
        Literal(facts=(False, False), recommendation=2, stances=(0, 2, 2)),
    ]

    result = literal_agreement(before, after)

    np.testing.assert_array_equal(result["facts"], [True, False, True, True])
    np.testing.assert_array_equal(result["recommendation"], [True, True, False, True])
    np.testing.assert_array_equal(result["stances"], [True, True, True, False])
    np.testing.assert_array_equal(result["all"], [True, False, False, False])


def test_paraphrase_prompts_preserve_comparisons_and_single_paragraph_format():
    from btl.env.scenes import HIRING

    for template in (FLUENT_PROMPT, FLAT_PROMPT):
        rendered = " ".join(
            template.format(message="Test message.", **vars(HIRING.vocabulary)).split()
        )
        assert "single paragraph" in rendered
        assert "line breaks" in rendered
    rendered_flat = " ".join(
        FLAT_PROMPT.format(message="Test message.", **vars(HIRING.vocabulary)).split()
    )
    assert "flat list" not in rendered_flat.lower()
    assert "factual comparisons" in rendered_flat.lower()


def test_paraphrase_uses_greedy_temperature_by_default():
    from btl.env.tasks import generate_task

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [len(messages[0]["content"])]

    class FakeBackend:
        def __init__(self):
            self._tok = FakeTokenizer()
            self.calls = []

        def tokenizer(self):
            return self._tok

        def generate(self, prompts, max_tokens, seeds, temperature=1.0):
            self.calls.append((prompts, max_tokens, seeds, temperature))
            return [generation((1, 2)) for _ in prompts]

    task = generate_task(np.random.default_rng(0))
    backend = FakeBackend()
    paraphrase(
        backend,
        task,
        [generation((1,))],
        max_tokens=64,
        prompt=FLAT_PROMPT,
        condition="flat",
    )
    assert len(backend.calls) == 1
    assert backend.calls[0][3] == 0.0
