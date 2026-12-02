from __future__ import annotations

import numpy as np
import pytest

from btl.metrics.cost import bits_per_token
from btl.metrics.information import (
    entropy_vs_log_loss,
    fit_inverse_temperature,
    gains,
    is_scale_invariant,
    is_temperature_scalable,
    loto_temperature_scale,
    null_information,
    posterior_entropy,
    ranking_metrics,
    recovered_information,
)

HYPOTHESES = 28
SAMPLES = 64


def uniform_prior(size: int = HYPOTHESES) -> np.ndarray:
    return np.full(size, -np.log(size))


def truth_indices(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, HYPOTHESES, SAMPLES)


def test_a_sharp_likelihood_recovers_the_whole_prior_entropy():
    truth = truth_indices()
    scores = np.full((SAMPLES, HYPOTHESES), -60.0)
    scores[np.arange(SAMPLES), truth] = 0.0
    result = recovered_information(scores, truth, uniform_prior())
    assert result.bits == pytest.approx(np.log2(HYPOTHESES), abs=1e-6)
    assert result.ruled_out == 0.0


def test_a_flat_likelihood_recovers_nothing():
    truth = truth_indices()
    result = recovered_information(
        np.zeros((SAMPLES, HYPOTHESES)), truth, uniform_prior()
    )
    assert result.bits == pytest.approx(0.0, abs=1e-12)


def test_a_misleading_likelihood_recovers_negative_information():
    truth = truth_indices()
    scores = np.zeros((SAMPLES, HYPOTHESES))
    scores[np.arange(SAMPLES), truth] = -10.0
    assert recovered_information(scores, truth, uniform_prior()).bits < 0


def test_ruled_out_samples_are_reported_not_averaged():
    truth = truth_indices()
    scores = np.full((SAMPLES, HYPOTHESES), -60.0)
    scores[np.arange(SAMPLES), truth] = 0.0
    scores[:8, :] = -np.inf
    result = recovered_information(scores, truth, uniform_prior())
    assert result.ruled_out == pytest.approx(8 / SAMPLES)
    assert result.bits == pytest.approx(np.log2(HYPOTHESES), abs=1e-6)


def test_every_sample_ruled_out_raises():
    truth = truth_indices()
    with pytest.raises(ZeroDivisionError):
        recovered_information(
            np.full((SAMPLES, HYPOTHESES), -np.inf), truth, uniform_prior()
        )


@pytest.mark.parametrize(
    "scores,prior",
    [
        (np.zeros((SAMPLES, HYPOTHESES)), uniform_prior(HYPOTHESES + 1)),
        (np.zeros((SAMPLES + 1, HYPOTHESES)), uniform_prior()),
        (np.zeros(HYPOTHESES), uniform_prior()),
    ],
)
def test_shape_mismatches_raise(scores, prior):
    with pytest.raises(ValueError):
        recovered_information(scores, truth_indices(), prior)


def test_pragmatic_gain_is_measured_against_the_naive_receiver():
    assert gains(exact=4.0, literal=3.0, naive=1.0) == {
        "pragmatic_gain": 2.0,
        "form_gain": 1.0,
    }


def test_posterior_entropy_spans_point_mass_to_uniform():
    flat = posterior_entropy(np.zeros((1, HYPOTHESES)), uniform_prior())
    assert flat[0] == pytest.approx(np.log2(HYPOTHESES))

    sharp = np.full((1, HYPOTHESES), -200.0)
    sharp[0, 3] = 0.0
    assert posterior_entropy(sharp, uniform_prior())[0] == pytest.approx(0.0, abs=1e-9)


def test_bits_per_token_divides_by_the_mean_length():
    assert bits_per_token(4.0, np.array([10, 30])) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        bits_per_token(1.0, np.array([0, 0]))


def test_entropy_vs_log_loss_avoids_float64_underflow():
    prior = uniform_prior(2)
    scores = np.array([[-1200.0, 0.0]])
    entropy, log_loss = entropy_vs_log_loss(scores, np.array([0]), prior)
    assert np.isfinite(entropy)
    assert np.isfinite(log_loss)
    assert entropy == pytest.approx(0.0, abs=1e-9)
    assert log_loss == pytest.approx(1200.0 / np.log(2.0), rel=1e-9)


def test_null_information_avoids_float64_underflow():
    prior = uniform_prior(2)
    scores = np.array([[0.0, -1200.0]])
    result = null_information(scores, prior)
    assert np.isfinite(result)
    assert result == pytest.approx(1.0 - 600.0 / np.log(2.0), rel=1e-9)

    zero_prior = np.array([np.log(0.25), np.log(0.75), -np.inf])
    scores_with_zero_prior = np.array([[0.0, -1200.0, -np.inf]])
    result_zero = null_information(scores_with_zero_prior, zero_prior)
    assert np.isfinite(result_zero)
    assert result_zero == pytest.approx(2.0 - 900.0 / np.log(2.0), rel=1e-9)


def test_null_information_is_neg_inf_when_positive_prior_hypothesis_has_neg_inf_score():
    prior = uniform_prior(2)
    scores = np.array([[0.0, -np.inf], [0.0, 0.0]])
    assert null_information(scores, prior) == -np.inf


def test_ranking_metrics_breaks_ties_uniformly():
    scores = np.array(
        [
            [0.0, -1.0, -2.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ]
    )
    truth = np.array([0, 0, 1])
    metrics = ranking_metrics(scores, truth)
    # Row 0: rank 0, top1 1.0; Row 1: rank 0.5, top1 0.5; Row 2: rank 1.5, top1 0.0
    assert metrics["top1"] == pytest.approx(0.5)
    assert metrics["top5"] == pytest.approx(1.0)
    assert metrics["median_rank"] == pytest.approx(0.5)
    assert metrics["mean_rank"] == pytest.approx(2.0 / 3.0)


def test_temperature_scaling_recovers_overconfident_off_policy_scores():
    rng = np.random.default_rng(7)
    prior = uniform_prior(16)
    n = 160
    groups = np.repeat(np.arange(4), n // 4)
    # Construct calibrated logits then inflate by 10x to simulate severe overconfidence.
    true_logits = rng.normal(0.0, 1.5, size=(n, 16))
    probs = np.exp(true_logits - true_logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    truth = np.array([rng.choice(16, p=p) for p in probs])

    overconfident = 10.0 * true_logits
    raw = recovered_information(overconfident, truth, prior).bits
    beta = fit_inverse_temperature(overconfident, truth, prior)
    scaled, per_group = loto_temperature_scale(overconfident, truth, prior, groups)
    calibrated = recovered_information(scaled, truth, prior).bits

    assert is_temperature_scalable(overconfident)
    assert not is_temperature_scalable(np.array([[0.0, -np.inf], [0.0, 0.0]]))
    assert 0.05 < beta < 0.2
    assert len(per_group) == 4
    assert calibrated > raw + 2.0
    assert calibrated > 0.0


def test_exact_decoder_retokenize_scores_message_text():
    from btl.env.tasks import generate_task
    from btl.receivers.exact import ExactDecoder
    from btl.types import Generation

    class FakeTokenizer:
        eos_token_id = 777

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, len(messages[0]["content"])]

        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(ch) for ch in text]

    class FakeBackend:
        def __init__(self, tok=None):
            self.seen_spans = []
            self._tok = tok if tok is not None else FakeTokenizer()

        def tokenizer(self):
            return self._tok

        def score(self, prefixes, spans):
            self.seen_spans = spans
            return [-float(len(s)) for s in spans]

    task = generate_task(np.random.default_rng(0))
    stopped = Generation(
        token_ids=(999, 998), text="hi", finish_reason="stop", cumulative_logprob=-1.0
    )
    truncated = Generation(
        token_ids=(999, 998), text="hi", finish_reason="length", cumulative_logprob=-1.0
    )

    backend_exact = FakeBackend()
    ExactDecoder(backend_exact, retokenize=False).log_likelihoods(task, [stopped], ())
    assert backend_exact.seen_spans[0] == [999, 998]

    backend_stop = FakeBackend()
    ExactDecoder(backend_stop, retokenize=True).log_likelihoods(task, [stopped], ())
    assert backend_stop.seen_spans[0] == [ord("h"), ord("i"), 777]

    backend_len = FakeBackend()
    ExactDecoder(backend_len, retokenize=True).log_likelihoods(task, [truncated], ())
    assert backend_len.seen_spans[0] == [ord("h"), ord("i")]

    class NoEosTokenizer(FakeTokenizer):
        eos_token_id = None

    backend_no_eos = FakeBackend(NoEosTokenizer())
    ExactDecoder(backend_no_eos, retokenize=True).log_likelihoods(task, [stopped], ())
    assert backend_no_eos.seen_spans[0] == [ord("h"), ord("i")]


def test_scale_invariance_separates_a_hard_model_from_an_unfittable_one():
    """A 0/-inf model needs no tilt, so its calibrated estimate is its raw one exactly.

    It cannot be temperature scaled either, and conflating the two reasons is what left the
    naive receiver with a null calibrated bit count beside a copied calibrated accuracy.
    """
    prior = uniform_prior(4)
    hard = np.where(
        np.eye(3, 4, dtype=bool) | np.eye(3, 4, k=1, dtype=bool), 0.0, -np.inf
    )
    assert is_scale_invariant(hard)
    assert not is_temperature_scalable(hard)
    for beta in (0.01, 1.0, 100.0):
        assert recovered_information(beta * hard, np.array([0, 1, 2]), prior).bits == (
            pytest.approx(recovered_information(hard, np.array([0, 1, 2]), prior).bits)
        )

    # a surviving spread among the finite entries is neither invariant nor fittable
    mixed = np.array([[0.0, -1.0, -np.inf, -np.inf], [0.0, -2.0, -np.inf, -np.inf]])
    assert not is_scale_invariant(mixed)
    assert not is_temperature_scalable(mixed)

    flat = np.zeros((3, 4))
    assert is_scale_invariant(flat)
    assert is_scale_invariant(np.full((2, 4), -np.inf))
    assert not is_scale_invariant(np.array([[0.0, 1.0], [0.0, 0.0]]))

    with pytest.raises(ValueError, match="positive infinity"):
        is_scale_invariant(np.array([[np.inf, 0.0]]))
    with pytest.raises(ValueError, match="2D"):
        is_scale_invariant(np.zeros(4))
