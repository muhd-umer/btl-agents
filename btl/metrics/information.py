from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

NATS_PER_BIT = float(np.log(2.0))


@dataclass(frozen=True)
class Information:
    bits: float
    ruled_out: float


def recovered_information(
    log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray
) -> Information:
    """The information in bits a receiver recovers about the sender's briefing.

    This is G(q) = E[log2 q(H | M) - log2 p(H)], the extra probability the posterior places on
    the true briefing. With the exact decoder's likelihood it is an unbiased estimate of the
    mutual information I(H;M), so one estimator serves all three receivers and the differences
    between them are exactly the pragmatic and form gains. For any q it is a lower bound on
    I(H;M) in expectation, with equality only when q is the true posterior

    A 0/1 observation model can rule the true briefing out, which sends G to minus infinity for
    that sample. Those samples are reported as a rate rather than averaged in, since one of them
    would otherwise swallow the whole estimate

    Args:
        log_scores: (S, |H|) log likelihood of sample s under every hypothesis, in nats
        true_index: (S,) index into |H| of the briefing each sample was actually drawn from
        log_prior: (|H|,) log p(h)

    Returns:
        The estimate over surviving samples, with the fraction of samples that ruled the truth out

    Raises:
        ValueError: on a shape mismatch
        ZeroDivisionError: if every sample ruled the true briefing out
    """
    if log_scores.ndim != 2 or log_scores.shape[0] != true_index.shape[0]:
        raise ValueError(
            f"log_scores {log_scores.shape} does not align with {true_index.shape[0]} samples"
        )
    if log_scores.shape[1] != log_prior.shape[0]:
        raise ValueError(
            f"log_scores has {log_scores.shape[1]} hypotheses, prior has {log_prior.shape[0]}"
        )

    rows = np.arange(log_scores.shape[0])
    truth = log_scores[rows, true_index]
    marginal = logsumexp(log_prior[None, :] + log_scores, axis=1)
    alive = np.isfinite(truth)
    if not alive.any():
        raise ZeroDivisionError(
            "every sample ruled the true briefing out; G(q) is minus infinity throughout"
        )
    return Information(
        bits=float(np.mean(truth[alive] - marginal[alive]) / NATS_PER_BIT),
        ruled_out=float(1.0 - alive.mean()),
    )


def gains(exact: float, literal: float, naive: float) -> dict[str, float]:
    """Split a message's information into what is said and how it is said.

    The pragmatic gain is measured against the naive receiver rather than against zero: a
    receiver that reads stated facts at face value already recovers a substantial part of the
    briefing, and crediting that to pragmatics would overstate it

    Args:
        exact: I(H;M) in bits, from the exact decoder
        literal: I(H;L(M)) in bits, from the pragmatic literal receiver
        naive: G(q_naive) in bits, from the naive literal receiver

    Returns:
        The pragmatic gain and the form gain, both in bits
    """
    return {"pragmatic_gain": literal - naive, "form_gain": exact - literal}


def posterior_probabilities(log_scores: np.ndarray, log_prior: np.ndarray) -> np.ndarray:
    """Normalized posterior over hypotheses for each sample.

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        log_prior: (|H|,) log p(h)

    Returns:
        An (S, |H|) array of probabilities
    """
    log_joint = log_prior[None, :] + log_scores
    return np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))


def posterior_entropy(log_scores: np.ndarray, log_prior: np.ndarray) -> np.ndarray:
    """Entropy in bits of each sample's posterior over hypotheses.

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        log_prior: (|H|,) log p(h)

    Returns:
        An (S,) array of entropies
    """
    posterior = posterior_probabilities(log_scores, log_prior)
    safe = np.where(posterior > 0, posterior, 1.0)
    return -np.sum(posterior * np.log2(safe), axis=1)


def entropy_vs_log_loss(
    log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray
) -> tuple[float, float]:
    """Mean posterior entropy against the posterior's log loss.

    The log loss is the mean surprisal of the true hypothesis, -log q(h_true). A correct
    posterior satisfies E[H(q)] = E[-log q(h_true)], because the truth is then distributed as
    q. An overconfident decoder reports less entropy than log loss, an underconfident one more

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        true_index: (S,) index of the hypothesis each sample was drawn from
        log_prior: (|H|,) log p(h)

    Returns:
        Mean entropy and log loss, both in bits
    """
    posterior = posterior_probabilities(log_scores, log_prior)
    truth = posterior[np.arange(len(true_index)), true_index]
    entropy = posterior_entropy(log_scores, log_prior)
    return float(np.mean(entropy)), float(np.mean(-np.log2(truth)))


def reliability_diagram(probabilities: np.ndarray, outcomes: np.ndarray, bins: int = 10) -> dict:
    """Predicted probability against observed frequency, bin by bin.

    A calibrated decoder lies on the diagonal: among the hypotheses it assigns probability p,
    a p fraction really are the true one. The summary is the expected calibration error, the
    count-weighted mean gap between the two

    Args:
        probabilities: flat array of posterior probabilities assigned to hypotheses
        outcomes: boolean array, True where that hypothesis was the true one
        bins: number of equal-width bins over [0, 1]

    Returns:
        Per-bin mean predicted probability, observed frequency and count, plus `ece`
    """
    if probabilities.shape != outcomes.shape:
        raise ValueError(f"{probabilities.shape} probabilities but {outcomes.shape} outcomes")

    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    predicted, observed, counts = [], [], []
    for b in range(bins):
        mask = index == b
        counts.append(int(mask.sum()))
        predicted.append(float(probabilities[mask].mean()) if mask.any() else float("nan"))
        observed.append(float(outcomes[mask].mean()) if mask.any() else float("nan"))

    counts_array = np.array(counts, dtype=float)
    gaps = np.abs(np.array(predicted) - np.array(observed))
    populated = counts_array > 0
    error = float(np.sum(gaps[populated] * counts_array[populated]) / counts_array.sum())
    return {"predicted": predicted, "observed": observed, "counts": counts, "ece": error}


def null_information(log_scores: np.ndarray, log_prior: np.ndarray) -> float:
    """What G(q) becomes when the message is paired with a briefing drawn independently of it.

    Pairing at random leaves -E[KL(prior || posterior)], which is strictly negative for any
    decoder that conditions on the message at all. A value near zero is the failure signal: it
    means the posterior barely moved off the prior

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        log_prior: (|H|,) log p(h)

    Returns:
        The exact expectation in bits, with no sampling noise
    """
    posterior = posterior_probabilities(log_scores, log_prior)
    prior = np.exp(log_prior)[None, :]
    ratio = np.where(posterior > 0, np.log2(np.where(posterior > 0, posterior, 1.0) / prior), -np.inf)
    return float(np.mean(np.sum(prior * ratio, axis=1)))


def permutation_information(
    log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray, rng: np.random.Generator
) -> Information:
    """G(q) recomputed after permuting which message belongs to which briefing.

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        true_index: (S,) index of the hypothesis each sample was drawn from
        log_prior: (|H|,) log p(h)
        rng: source of the permutation

    Returns:
        The estimate under the shuffled pairing, which should match
        null_information up to sampling noise
    """
    return recovered_information(log_scores, rng.permutation(true_index), log_prior)
