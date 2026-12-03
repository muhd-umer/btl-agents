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


def test_identified_gains_drops_a_pinned_task_from_every_condition():
    """A gain is a difference, so a task whose tilt is unidentified has to leave all three
    conditions at once. Dropping it from one side alone compares two different message sets.
    """
    from experiments.paraphrase import identified_gains

    log_prior = np.full(4, -np.log(4))
    truth = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    tasks = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    def block(strength_by_task):
        rows = []
        for h, task in zip(truth, tasks):
            row = np.full(4, -strength_by_task[task], dtype=float)
            row[h] = 0.0
            rows.append(row)
        return np.array(rows)

    scaled = {
        # task 1 is where the conditions separate; task 0 is identical across them
        "original": block({0: 3.0, 1: 6.0}),
        "fluent": block({0: 3.0, 1: 3.0}),
        "flat": block({0: 3.0, 1: 1.0}),
    }
    everything = identified_gains(scaled, truth, tasks, log_prior, set())
    assert everything["identified_messages"] == 8
    assert everything["calibrated_form_bits_identified"] > 0.0
    assert everything["calibrated_wording_bits_identified"] > 0.0

    # excluding task 1 must flatten both gains, since task 0 separates nothing
    without = identified_gains(scaled, truth, tasks, log_prior, {1})
    assert without["identified_messages"] == 4
    assert without["calibrated_form_bits_identified"] == pytest.approx(0.0, abs=1e-9)
    assert without["calibrated_wording_bits_identified"] == pytest.approx(0.0, abs=1e-9)

    # nothing identified leaves no gain to report rather than an empty-slice error
    none_left = identified_gains(scaled, truth, tasks, log_prior, {0, 1})
    assert none_left["identified_messages"] == 0
    assert none_left["calibrated_form_bits_identified"] is None
    assert none_left["calibrated_wording_bits_identified"] is None
