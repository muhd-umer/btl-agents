from __future__ import annotations

import numpy as np
import pytest

from btl.env.prompts import BUDGET_INSTRUCTION, sender_prefix_ids
from btl.env.tasks import generate_task
from btl.receivers.pragmatic import validate_fit_draws


class EchoTokenizer:
    """Returns the rendered prompt text so a test can read what the sender was told."""

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]


@pytest.fixture(scope="module")
def task():
    return generate_task(np.random.default_rng(0))


def render(task, budget):
    return sender_prefix_ids(
        EchoTokenizer(), task, task.hypothesis_text(0), (), budget=budget
    )


def test_a_budget_is_instructed_in_the_prompt(task):
    uncapped = render(task, None)
    capped = render(task, 10)

    assert BUDGET_INSTRUCTION.format(budget=10) in capped
    assert "at most" not in uncapped
    assert capped != uncapped


def test_the_uncapped_arm_renders_exactly_what_it_did_before_budgets_existed(task):
    assert render(task, None) == sender_prefix_ids(
        EchoTokenizer(), task, task.hypothesis_text(0), ()
    )


def test_distinct_budgets_render_distinct_prompts(task):
    rendered = {budget: render(task, budget) for budget in (5, 10, 20, 50)}
    assert len(set(rendered.values())) == 4


def test_a_nonpositive_budget_is_rejected(task):
    for bad in (0, -1):
        with pytest.raises(ValueError, match="budget must be positive"):
            render(task, bad)


def test_every_receiver_renders_the_senders_prompt(task):
    """The decoders score under sender_prefix_ids, so one budget argument reaches them all.

    A receiver that forgot to pass it would score messages under a prompt the sender never saw,
    which validate_prompts turns into a hard failure rather than a silent bias
    """
    import inspect

    from btl.controls import batch_invariance_err, replay_err
    from btl.env.dialogue import (
        draw_estimator_samples,
        run_dialogue,
        validate_prompts,
    )
    from btl.receivers.exact import ExactDecoder
    from btl.receivers.pragmatic import PragmaticLiteral

    for target in (
        run_dialogue,
        draw_estimator_samples,
        validate_prompts,
        replay_err,
        batch_invariance_err,
        ExactDecoder.__init__,
        PragmaticLiteral.__init__,
    ):
        assert "budget" in inspect.signature(target).parameters, target.__qualname__


def test_a_fit_draw_store_refuses_a_different_budget(tmp_path):
    validate_fit_draws(tmp_path, model="m", max_tokens=16, seed=0, budget=10)
    validate_fit_draws(tmp_path, model="m", max_tokens=16, seed=0, budget=10)
    with pytest.raises(ValueError, match="rather than mixing draws"):
        validate_fit_draws(tmp_path, model="m", max_tokens=16, seed=0, budget=20)
    with pytest.raises(ValueError, match="rather than mixing draws"):
        validate_fit_draws(tmp_path, model="m", max_tokens=16, seed=0, budget=None)
