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


def simulate_mention_draws(
    rng,
    hypotheses=84,
    facts=8,
    held=3,
    samples=32,
    rate_in=0.6,
    rate_out=0.02,
    sep=4.0,
    noise=2.0,
):
    """Draws from a known sender: holders state a fact at rate_in, others at rate_out."""
    import numpy as np

    contains = np.zeros((hypotheses, facts), dtype=bool)
    for h in range(hypotheses):
        contains[h, rng.choice(facts, held, replace=False)] = True
    membership = np.repeat(contains, samples, axis=0)
    stated = rng.random(membership.shape) < np.where(membership, rate_in, rate_out)
    margins = np.where(
        stated,
        rng.normal(sep, noise, membership.shape),
        rng.normal(-sep, noise, membership.shape),
    )
    return contains, membership, margins


def test_margin_calibration_recovers_the_mention_rates_it_never_observes():
    """The generative story ties the unobserved mention to the observed membership, so the
    rates the fit is never shown have to come back out."""
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration

    rng = np.random.default_rng(0)
    _, membership, margins = simulate_mention_draws(rng, rate_in=0.6, rate_out=0.02)

    fitted = fit_margin_calibration(margins, membership)

    assert fitted.rate_in.mean() == pytest.approx(0.6, abs=0.06)
    assert fitted.rate_out.mean() == pytest.approx(0.02, abs=0.02)
    assert np.all(fitted.slope > 0.0)


def test_margin_calibration_does_not_inherit_the_silence_of_holders():
    """A silent holder is still a holder. Calibrating against membership rather than mention
    reads every silence as a hallucination, inflating the table's false-positive rate and so
    quietly weakening the literal baseline."""
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration, mention_logs

    rng = np.random.default_rng(0)
    contains, membership, margins = simulate_mention_draws(rng, rate_out=0.02)
    samples = len(margins) // len(contains)

    fitted = fit_margin_calibration(margins, membership)
    stated_prob = np.exp(mention_logs(fitted.log_odds(margins))[0])
    counts = stated_prob.reshape(len(contains), samples, -1).sum(1)
    absent = ~contains
    p_out = ((counts * absent).sum(0) + 0.5) / (absent.sum(0) * samples + 1.0)

    assert p_out.mean() < 0.10


def test_margin_calibration_subsumes_the_threshold_family():
    """A hard cut is the large-slope limit, so a parser that is always right recovers the cut
    that made the labels rather than a constant chosen in advance."""
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration

    rng = np.random.default_rng(1)
    margins = rng.uniform(-10.0, 10.0, size=(4000, 1))
    fitted = fit_margin_calibration(margins, margins > -4.0)

    assert fitted.slope[0] > 1.0
    assert -fitted.offset[0] / fitted.slope[0] == pytest.approx(-4.0, abs=0.5)
    assert fitted.rate_in[0] > 0.9
    assert fitted.rate_out[0] < 0.1


def test_margin_calibration_invents_no_evidence_from_an_uninformative_parser():
    """Where the rates coincide the slope is unidentified and the optimiser lands anywhere on
    that ridge. What must hold is downstream: a margin independent of membership leaves the
    table flat, so no runaway slope turns noise into bits."""
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration, mention_logs

    for seed in range(3):
        rng = np.random.default_rng(seed)
        contains = np.zeros((84, 8), dtype=bool)
        for h in range(84):
            contains[h, rng.choice(8, 3, replace=False)] = True
        membership = np.repeat(contains, 32, axis=0)
        margins = rng.normal(0.0, 2.0, membership.shape)

        fitted = fit_margin_calibration(margins, membership)
        stated_prob = np.exp(mention_logs(fitted.log_odds(margins))[0])
        counts = stated_prob.reshape(84, 32, -1).sum(1)
        p_in = ((counts + 0.5) / 33.0)[contains].mean()
        absent = ~contains
        p_out = (((counts * absent).sum(0) + 0.5) / (absent.sum(0) * 32 + 1.0)).mean()

        assert p_in == pytest.approx(p_out, abs=0.08)


def test_margin_calibration_refuses_a_fact_with_one_class():
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration

    margins = np.linspace(-2.0, 2.0, 16).reshape(-1, 1)
    with pytest.raises(ValueError, match="no calibration draw"):
        fit_margin_calibration(margins, np.zeros_like(margins, dtype=bool))
    with pytest.raises(ValueError, match="every calibration draw"):
        fit_margin_calibration(margins, np.ones_like(margins, dtype=bool))


def test_calibrated_counts_match_thresholded_ones_when_the_parser_is_certain():
    """At infinite confidence the expected counts collapse onto the integer counts a
    threshold would have produced, so the calibrated read generalises it."""
    import numpy as np

    from btl.receivers.base import fact_matrix
    from btl.receivers.parse import hard_mention_logs, mention_logs
    from btl.receivers.pragmatic import fit

    task = generate_task(np.random.default_rng(0))
    contains = fact_matrix(task)
    options = task.num_options
    samples = 2
    draws = np.repeat(contains, samples, axis=0)
    rec = np.zeros(len(draws), dtype=int)
    stance = np.zeros((len(draws), options), dtype=int)

    hard_tables = fit(draws, rec, stance, task, samples, 0.5, calibrate=False)
    soft_tables = fit(
        None,
        rec,
        stance,
        task,
        samples,
        0.5,
        calibrate=False,
        mention_log_probs=mention_logs(np.where(draws, 80.0, -80.0)),
    )

    np.testing.assert_allclose(hard_tables.mention, soft_tables.mention, atol=1e-12)
    np.testing.assert_allclose(np.exp(hard_mention_logs(draws)[0]), draws.astype(float))


def test_margin_calibration_flags_the_facts_whose_rates_sit_on_a_ridge():
    """A fitted rate is only an estimate where the margin moved the map. Averaging the flat
    facts in with the rest reports a mention rate the data never constrained."""
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration

    rng = np.random.default_rng(3)
    _, membership, margins = simulate_mention_draws(rng, facts=4, held=2)
    # a fifth fact whose margin is constant, so no slope can separate its holders
    membership = np.hstack([membership, membership[:, :1]])
    margins = np.hstack([margins, np.zeros((len(margins), 1))])

    fitted = fit_margin_calibration(margins, membership)
    dead = fitted.unidentified()

    assert dead.tolist() == [False, False, False, False, True]
    assert fitted.spread[-1] == pytest.approx(0.0)
    assert np.all(fitted.spread[:-1] > 1.0)
    # the live facts still recover the rates they were simulated from
    assert fitted.rate_out[~dead].mean() == pytest.approx(0.02, abs=0.02)


def test_margin_calibration_reads_the_parser_rates_off_its_own_sign():
    """The fitted rates absorb misspecification, so the figure worth checking them against
    is what the parser's sign actually did. Membership is known by construction, so it needs
    no labelling and its precision grows with the draw count."""
    import numpy as np

    from btl.receivers.parse import fit_margin_calibration

    rng = np.random.default_rng(4)
    _, membership, margins = simulate_mention_draws(rng, rate_in=0.6, rate_out=0.02)
    fitted = fit_margin_calibration(margins, membership)
    stated = margins > 0.0

    for fact in range(margins.shape[1]):
        held = membership[:, fact]
        assert fitted.argmax_in[fact] == pytest.approx(stated[held, fact].mean())
        assert fitted.argmax_out[fact] == pytest.approx(stated[~held, fact].mean())

    # a noisy parser crosses zero on draws that never stated the fact, so its rate sits
    # above the simulated one; that gap is the parser error no fitted rate can show
    assert fitted.argmax_out.mean() > 0.02

    _, clean_membership, clean_margins = simulate_mention_draws(
        rng, rate_in=0.6, rate_out=0.02, sep=20.0, noise=1.0
    )
    clean = fit_margin_calibration(clean_margins, clean_membership)
    assert clean.argmax_in.mean() == pytest.approx(0.6, abs=0.06)
    assert clean.argmax_out.mean() == pytest.approx(0.02, abs=0.02)
