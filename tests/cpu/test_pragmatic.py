from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.metrics.information import entropy_vs_log_loss
from btl.receivers.base import fact_matrix
from btl.receivers.exact import ExactDecoder, retokenize_span
from btl.receivers.naive import NaiveLiteral
from btl.receivers.parse import hard_mention_logs, STANCES, private_facts, stated_facts
from btl.receivers.pragmatic import (
    LiteralModel,
    PragmaticLiteral,
    _log_likelihood_components,
    encode,
    fit,
)
from btl.types import Generation

SAMPLES = 32
P_IN, P_OUT = 0.70, 0.05


@pytest.fixture(scope="module")
def drawn():
    """Simulated draws in the hypothesis-major order fit expects."""
    task = generate_task(np.random.default_rng(0))
    rng = np.random.default_rng(1)
    contains = fact_matrix(task)
    per_draw = np.repeat(contains, SAMPLES, axis=0)

    stated = np.where(
        per_draw, rng.random(per_draw.shape) < P_IN, rng.random(per_draw.shape) < P_OUT
    )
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
    only_first = np.zeros(
        (len(task.hypotheses) * SAMPLES, contains.shape[1]), dtype=bool
    )
    only_first[:SAMPLES, 0] = True

    fitted = fit(only_first, recommendation, stance, task, SAMPLES, 0.5)
    assert fitted.mention[0, 0] > 0.9
    assert fitted.mention[1:, 0].max() < 0.1


def test_per_fact_p_out_isolates_noisy_fact_and_handles_always_present_fact(drawn):
    task, contains, _, recommendation, stance = drawn
    rng = np.random.default_rng(7)
    per_draw = np.repeat(contains, SAMPLES, axis=0)

    # Fact 0 has a very high false-positive rate (0.75) when absent; all other facts are clean (0.01).
    p_out_true = np.full(contains.shape[1], 0.01)
    p_out_true[0] = 0.75
    stated = np.where(
        per_draw,
        rng.random(per_draw.shape) < 0.85,
        rng.random(per_draw.shape) < p_out_true[None, :],
    )

    fitted = fit(stated, recommendation, stance, task, SAMPLES, 0.5)

    # Noisy fact's p_out reflects its high false-positive rate without corrupting clean facts.
    absent_0 = ~contains[:, 0]
    assert absent_0.any()
    assert fitted.mention[absent_0, 0].mean() == pytest.approx(0.75, abs=0.08)
    other_absent = ~contains[:, 1:]
    assert fitted.mention[:, 1:][other_absent].max() < 0.08

    # Handle smoothing=0.0 when a private fact appears in every hypothesis (absent_draws == 0).
    pool = private_facts(task)
    first_private = pool[0]
    all_contain_first = tuple(
        tuple(sorted(set(h) | {first_private})) for h in task.hypotheses
    )
    task_all_first = replace(task, hypotheses=all_contain_first)
    fitted_zero = fit(stated, recommendation, stance, task_all_first, SAMPLES, 0.0)
    assert np.all(np.isfinite(fitted_zero.mention))


def test_loo_calibration_reduces_overconfidence_on_coupled_blocks():
    task = generate_task(np.random.default_rng(2))
    hypotheses, options = len(task.hypotheses), task.num_options
    contains = fact_matrix(task)
    n_facts = contains.shape[1]

    def sample_coupled(rng: np.random.Generator, n_per_h: int):
        # Weak mention signal plus strongly coupled recommendation & K stances:
        # every stance is deterministically derived from the noisy recommendation, so Naive Bayes
        # double-counts the same latent choice K + 1 times.
        per_draw = np.repeat(contains, n_per_h, axis=0)
        stated = np.where(
            per_draw,
            rng.random(per_draw.shape) < 0.65,
            rng.random(per_draw.shape) < 0.20,
        )
        # Each hypothesis leans mildly toward one option (55% vs uniform noise).
        preferred = np.arange(hypotheses) % options
        rec_list = []
        stance_list = []
        for h in range(hypotheses):
            for _ in range(n_per_h):
                if rng.random() < 0.55:
                    rec = int(preferred[h])
                else:
                    rec = int(rng.integers(0, options))
                rec_list.append(rec)
                # Stance for every option is completely redundant with recommendation.
                stance_list.append([2 if k == rec else 0 for k in range(options)])
        return (
            stated,
            np.array(rec_list, dtype=int),
            np.array(stance_list, dtype=int),
        )

    samples = 16
    train_s, train_r, train_st = sample_coupled(np.random.default_rng(10), samples)
    test_s, test_r, test_st = sample_coupled(np.random.default_rng(99), 40)
    test_truth = np.repeat(np.arange(hypotheses), 40)

    calibrated = fit(train_s, train_r, train_st, task, samples, 0.5, calibrate=True)
    uncalibrated = fit(train_s, train_r, train_st, task, samples, 0.5, calibrate=False)

    assert uncalibrated.weights == (1.0, 1.0, 1.0)
    assert all(0.0 <= w <= 1.0 for w in calibrated.weights)
    w_m, w_r, w_s = calibrated.weights
    # Redundant recommendation + K stances should be substantially down-weighted.
    assert w_r + w_s < 1.2

    def eval_ll(model: LiteralModel):
        ll_m, ll_r, ll_s = _log_likelihood_components(
            model.mention,
            model.recommendation,
            model.stance,
            *hard_mention_logs(test_s),
            test_r,
            test_st,
        )
        wm, wr, ws = model.weights
        return wm * ll_m + wr * ll_r + ws * ll_s

    cal_ent, cal_nll = entropy_vs_log_loss(
        eval_ll(calibrated), test_truth, task.log_prior
    )
    raw_ent, raw_nll = entropy_vs_log_loss(
        eval_ll(uncalibrated), test_truth, task.log_prior
    )
    assert cal_nll < raw_nll
    assert abs(cal_nll - cal_ent) < abs(raw_nll - raw_ent)

    # Backwards-compatible 3-arg construction and samples=1 fallback.
    legacy = LiteralModel(
        calibrated.mention, calibrated.recommendation, calibrated.stance
    )
    assert legacy.weights == (1.0, 1.0, 1.0)

    one_s = train_s[::samples]
    one_r = train_r[::samples]
    one_st = train_st[::samples]
    single = fit(one_s, one_r, one_st, task, samples=1, smoothing=0.5, calibrate=True)
    assert single.weights == (1.0, 1.0, 1.0)
    assert n_facts == len(private_facts(task))


def test_vectorized_loo_matches_bruteforce_reference():
    task = generate_task(np.random.default_rng(5))
    # Use a small subset of hypotheses for fast brute-force verification.
    small_task = replace(task, hypotheses=task.hypotheses[:4])
    hypotheses = len(small_task.hypotheses)
    samples = 5
    alpha = 0.5
    rng = np.random.default_rng(123)
    contains = fact_matrix(small_task)
    per_draw = np.repeat(contains, samples, axis=0)
    stated = np.where(
        per_draw, rng.random(per_draw.shape) < 0.7, rng.random(per_draw.shape) < 0.15
    )
    recommendation = rng.integers(0, small_task.num_options + 1, hypotheses * samples)
    stance = rng.integers(
        0, len(STANCES), (hypotheses * samples, small_task.num_options)
    )

    fitted = fit(
        stated, recommendation, stance, small_task, samples, alpha, calibrate=True
    )

    # Brute-force LOO log-likelihood components for every draw i.
    n = hypotheses * samples
    bf_m = np.zeros((n, hypotheses))
    bf_r = np.zeros((n, hypotheses))
    bf_s = np.zeros((n, hypotheses))
    for i in range(n):
        h_true = i // samples
        absent = ~contains
        # Build LOO tables excluding draw i from hypothesis h_true.
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        fact_counts = np.zeros((hypotheses, contains.shape[1]), dtype=float)
        rec_counts = np.zeros((hypotheses, small_task.num_options + 1), dtype=float)
        st_counts = np.zeros(
            (hypotheses, small_task.num_options, len(STANCES)), dtype=float
        )
        n_h = np.full(hypotheses, samples, dtype=float)
        n_h[h_true] -= 1.0
        for j in range(n):
            if j == i:
                continue
            hj = j // samples
            fact_counts[hj] += stated[j]
            rec_counts[hj, recommendation[j]] += 1.0
            for k in range(small_task.num_options):
                st_counts[hj, k, stance[j, k]] += 1.0

        p_in = (fact_counts + alpha) / (n_h[:, None] + 2 * alpha)
        absent_draws = (absent * n_h[:, None]).sum(axis=0)
        out_counts = (fact_counts * absent).sum(axis=0)
        p_out = (out_counts + alpha) / (absent_draws + 2 * alpha)
        mention_i = np.where(contains, p_in, p_out[None, :])
        rec_i = (rec_counts + alpha) / (
            n_h[:, None] + (small_task.num_options + 1) * alpha
        )
        st_i = (st_counts + alpha) / (n_h[:, None, None] + len(STANCES) * alpha)

        m_i, r_i, s_i = _log_likelihood_components(
            mention_i,
            rec_i,
            st_i,
            *hard_mention_logs(stated[i : i + 1]),
            recommendation[i : i + 1],
            stance[i : i + 1],
        )
        bf_m[i], bf_r[i], bf_s[i] = m_i[0], r_i[0], s_i[0]

    # Verify fitted.weights minimizes brute-force LOO NLL on [0, 1]^3.
    from scipy.optimize import minimize

    true_h = np.repeat(np.arange(hypotheses), samples)
    draw_idx = np.arange(n)

    def bf_nll(w):
        z = small_task.log_prior[None, :] + w[0] * bf_m + w[1] * bf_r + w[2] * bf_s
        shift = z.max(axis=1, keepdims=True)
        lse = shift[:, 0] + np.log(np.exp(z - shift).sum(axis=1))
        return float(np.mean(lse - z[draw_idx, true_h]))

    res = minimize(bf_nll, x0=np.ones(3), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 3)
    np.testing.assert_allclose(fitted.weights, res.x, atol=1e-4)


def test_empty_messages_short_circuit_receivers_and_helpers():
    task = generate_task(np.random.default_rng(0))

    class ExplodingBackend:
        def tokenizer(self):
            raise AssertionError("tokenizer should not be called for empty messages")

        def generate(self, *args, **kwargs):
            raise AssertionError("generate should not be called for empty messages")

        def score(self, *args, **kwargs):
            raise AssertionError("score should not be called for empty messages")

        def generate_structured(self, *args, **kwargs):
            raise AssertionError(
                "generate_structured should not be called for empty messages"
            )

    class ExplodingParser:
        name = "exploding"

        def parse(self, *args, **kwargs):
            raise AssertionError("parse should not be called for empty messages")

    backend = ExplodingBackend()
    parser = ExplodingParser()

    naive_ll = NaiveLiteral(parser).log_likelihoods(task, [], ())
    assert naive_ll.shape == (0, len(task.hypotheses))
    assert naive_ll.dtype == float

    prag_ll = PragmaticLiteral(backend, parser, max_tokens=32).log_likelihoods(
        task, [], ()
    )
    assert prag_ll.shape == (0, len(task.hypotheses))
    assert prag_ll.dtype == float

    exact_ll = ExactDecoder(backend).log_likelihoods(task, [], ())
    assert exact_ll.shape == (0, len(task.hypotheses))
    assert exact_ll.dtype == float

    enc_facts, enc_rec, enc_stance = encode([], task)
    assert enc_facts.shape == (0, len(private_facts(task)))
    assert enc_facts.dtype == bool
    assert enc_rec.shape == (0,)
    assert enc_rec.dtype == int
    assert enc_stance.shape == (0, task.num_options)
    assert enc_stance.dtype == int

    empty_stated = stated_facts([], num_facts=len(private_facts(task)))
    assert empty_stated.shape == (0, len(private_facts(task)))
    assert empty_stated.dtype == bool


def test_retokenize_span_immediate_eos_vs_empty_length():
    class MiniTokenizer:
        def __init__(self, eos_token_id: int | None) -> None:
            self.eos_token_id = eos_token_id

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            assert add_special_tokens is False
            return [ord(c) for c in text]

    immediate_stop = Generation(
        token_ids=(99,), text="", finish_reason="stop", cumulative_logprob=-1.0
    )
    empty_truncated = Generation(
        token_ids=(), text="", finish_reason="length", cumulative_logprob=0.0
    )

    assert retokenize_span(MiniTokenizer(eos_token_id=99), immediate_stop) == [99]
    with pytest.raises(ValueError, match="empty token span"):
        retokenize_span(MiniTokenizer(eos_token_id=99), empty_truncated)
    with pytest.raises(ValueError, match="empty token span"):
        retokenize_span(MiniTokenizer(eos_token_id=None), immediate_stop)


def test_fitted_calibration_aligns_with_the_hypothesis_each_draw_came_from():
    """The whole fit rests on those by-construction labels lining up with the draws, so a
    parser that reads the briefing must return a positive slope on every fact and a mention
    table that separates held facts from unheld ones."""
    from btl.receivers.parse import LiteralParser
    from tests.cpu.test_literal_parser import StubBackend

    task = generate_task(np.random.default_rng(0))
    pool = private_facts(task)
    fact_texts = {task.fact_text(index) for index in pool}

    def score_fn(prompt: str, candidate: str) -> float:
        if "Does the message state this?" not in prompt:
            return -0.5 if candidate in ("None", "neutral") else -2.0
        message, _, rest = prompt.partition('\n\nStatement: "')
        statement = rest.split('"\n\n')[0]
        assert statement in fact_texts
        # noisy on purpose: a separable parser would drive the slope to the optimiser bound
        # and tell us nothing about whether the labels were aligned
        jitter = 2.0 * (hash((statement, len(message))) % 7 - 3) / 3.0
        present = statement in message
        return (3.0 if present else -3.0) + jitter if candidate == "Yes" else 0.0

    class DrawBackend(StubBackend):
        def generate(self, prompts, max_tokens, seeds, temperature=1.0):
            # the message is the prompt, so it carries exactly the briefing it was drawn from
            return [
                Generation(
                    token_ids=tuple(prompt),
                    text=self.tokenizer().decode_one(prompt).removeprefix("prompt:"),
                    finish_reason="stop",
                    cumulative_logprob=0.0,
                )
                for prompt in prompts
            ]

    backend = DrawBackend(score_fn)
    receiver = PragmaticLiteral(
        backend, LiteralParser(backend), max_tokens=32, samples=2, calibrate=False
    )
    model, calibration = receiver.fitted(task, ())

    assert np.all(calibration.slope > 0.0)
    contains = fact_matrix(task)
    assert model.mention[contains].mean() > model.mention[~contains].mean()
