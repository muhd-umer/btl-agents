from __future__ import annotations

import numpy as np
import pytest

from btl.metrics.cost import bits_per_token
from btl.metrics.information import gains, posterior_entropy, recovered_information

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
