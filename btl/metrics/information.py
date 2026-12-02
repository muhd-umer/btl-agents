from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

log = logging.getLogger(__name__)

LOG_BETA_BOUNDS = (-9.2, 2.3)


def beta_unidentified(beta: float, atol: float = 1e-3) -> bool:
    """Whether a fitted tilt sits at an end of the search range.

    Args:
        beta: a fitted inverse temperature
        atol: tolerance in log beta

    Returns:
        True when the supremum was not attained inside the range
    """
    lower, upper = LOG_BETA_BOUNDS
    log_beta = float(np.log(beta))
    return min(log_beta - lower, upper - log_beta) < atol


NATS_PER_BIT = float(np.log(2.0))


@dataclass(frozen=True)
class Information:
    bits: float
    ruled_out: float


def priors_match(priors: Sequence[np.ndarray]) -> bool:
    """Whether a non-empty sequence of priors shares the same shape and values."""
    if not priors:
        return False
    first = np.asarray(priors[0])
    return all(
        np.asarray(p).shape == first.shape and np.allclose(p, first) for p in priors[1:]
    )


def _log_posterior(log_scores: np.ndarray, log_prior: np.ndarray) -> np.ndarray:
    """Row-normalized log posterior, handling all--inf degenerate rows without NaN warnings."""
    if log_scores.ndim != 2 or log_scores.shape[0] == 0:
        raise ValueError("log_scores must be a non-empty 2D array")
    if log_prior.ndim != 1 or log_scores.shape[1] != log_prior.shape[0]:
        raise ValueError(
            f"log_scores has {log_scores.shape[1]} hypotheses, prior has {log_prior.shape[0]}"
        )
    if log_scores.shape[1] == 0:
        raise ValueError("log_scores must contain at least one hypothesis")

    log_joint = log_prior[None, :] + log_scores
    log_z = logsumexp(log_joint, axis=1, keepdims=True)
    log_post = np.full_like(log_joint, -np.inf, dtype=float)
    normal = np.isfinite(log_z[:, 0])
    if normal.any():
        log_post[normal] = log_joint[normal] - log_z[normal]
    corrupted = ~normal & (log_z[:, 0] != -np.inf)
    if corrupted.any():
        log_post[corrupted] = np.nan
    return log_post


def recovered_information(
    log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray
) -> Information:
    """The information in bits a receiver recovers about the sender's briefing.

    G(q) = E[log2 q(H | M) - log2 p(H)], the extra mass the posterior puts on the true
    briefing. One estimator serves all three receivers, so the differences between them are
    exactly the pragmatic and form gains, and for any q it is a lower bound on I(H;M) in
    expectation with equality only for the true posterior

    A 0/1 model can rule the truth out, sending G to minus infinity for that sample. Those are
    reported as a rate rather than averaged in, since one would swallow the estimate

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
    if log_scores.shape[0] == 0:
        raise ValueError("log_scores must contain at least one sample")
    if log_scores.shape[1] == 0:
        raise ValueError("log_scores must contain at least one hypothesis")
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


def posterior_probabilities(
    log_scores: np.ndarray, log_prior: np.ndarray
) -> np.ndarray:
    """Normalized posterior over hypotheses for each sample.

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        log_prior: (|H|,) log p(h)

    Returns:
        An (S, |H|) array of probabilities (zeros on degenerate all--inf rows)
    """
    return np.exp(_log_posterior(log_scores, log_prior))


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
    if log_scores.ndim != 2 or log_scores.shape[0] != true_index.shape[0]:
        raise ValueError(
            f"log_scores {log_scores.shape} does not align with {true_index.shape[0]} samples"
        )
    log_posterior = _log_posterior(log_scores, log_prior)
    log_truth = log_posterior[np.arange(len(true_index)), true_index]
    posterior = np.exp(log_posterior)
    safe = np.where(posterior > 0, posterior, 1.0)
    entropy = -np.sum(posterior * np.log2(safe), axis=1)
    return float(np.mean(entropy)), float(np.mean(-log_truth) / NATS_PER_BIT)


def reliability_diagram(
    probabilities: np.ndarray, outcomes: np.ndarray, bins: int = 10
) -> dict:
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
        raise ValueError(
            f"{probabilities.shape} probabilities but {outcomes.shape} outcomes"
        )
    if probabilities.size == 0:
        raise ValueError("probabilities must be non-empty")
    if bins < 1:
        raise ValueError(f"bins must be positive, got {bins}")

    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    predicted, observed, counts = [], [], []
    for b in range(bins):
        mask = index == b
        counts.append(int(mask.sum()))
        predicted.append(
            float(probabilities[mask].mean()) if mask.any() else float("nan")
        )
        observed.append(float(outcomes[mask].mean()) if mask.any() else float("nan"))

    counts_array = np.array(counts, dtype=float)
    gaps = np.abs(np.array(predicted) - np.array(observed))
    populated = counts_array > 0
    error = float(
        np.sum(gaps[populated] * counts_array[populated]) / counts_array.sum()
    )
    return {
        "predicted": predicted,
        "observed": observed,
        "counts": counts,
        "ece": error,
    }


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
    log_posterior = _log_posterior(log_scores, log_prior)
    prior = np.exp(log_prior)[None, :]
    positive = prior > 0
    safe_diff = np.where(positive, log_posterior, 0.0) - np.where(
        positive, log_prior[None, :], 0.0
    )
    terms = np.where(positive, prior * safe_diff / NATS_PER_BIT, 0.0)
    return float(np.mean(np.sum(terms, axis=1)))


def permutation_information(
    log_scores: np.ndarray,
    true_index: np.ndarray,
    log_prior: np.ndarray,
    rng: np.random.Generator,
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


def ranking_metrics(log_scores: np.ndarray, true_index: np.ndarray) -> dict[str, float]:
    """Temperature-invariant ranking metrics with exact random tie-breaking.

    Args:
        log_scores: (S, |H|) log likelihoods in nats
        true_index: (S,) index of the true hypothesis for each sample

    Returns:
        Expected top-1 accuracy, top-5 accuracy, median rank and mean rank (0 is best)
    """
    if log_scores.ndim != 2 or log_scores.shape[0] != true_index.shape[0]:
        raise ValueError(
            f"log_scores {log_scores.shape} does not align with {true_index.shape[0]} samples"
        )
    if log_scores.shape[0] == 0:
        raise ValueError("log_scores must contain at least one sample")
    if log_scores.shape[1] == 0:
        raise ValueError("log_scores must contain at least one hypothesis")
    rows = np.arange(len(true_index))
    target = log_scores[rows, true_index]
    strictly_better = (log_scores > target[:, None]).sum(axis=1)
    tied = (log_scores == target[:, None]).sum(axis=1)

    top1 = np.where(strictly_better == 0, 1.0 / tied, 0.0)
    top5 = np.clip((5.0 - strictly_better) / tied, 0.0, 1.0)
    ranks = strictly_better + 0.5 * (tied - 1.0)
    return {
        "top1": float(np.mean(top1)),
        "top5": float(np.mean(top5)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }


def is_temperature_scalable(log_scores: np.ndarray) -> bool:
    """Whether scaling log_scores by a positive scalar beta can be cross-validated."""
    if log_scores.ndim != 2 or log_scores.shape[0] < 2 or log_scores.shape[1] < 2:
        return False
    if not np.all(np.isfinite(log_scores)):
        return False
    return bool(np.ptp(log_scores, axis=1).max() > 0.0)


def is_scale_invariant(log_scores: np.ndarray) -> bool:
    """Whether every positive tilt of these scores leaves the posterior unchanged.

    A hard 0/-inf model is the case that arises here: beta scales 0 to 0 and -inf to -inf, so
    the tilt cancels in the normalization and the calibrated estimate is the raw one exactly.
    Such a receiver cannot be temperature scaled, but it needs no scaling either

    Args:
        log_scores: (S, |H|) log likelihoods in nats

    Returns:
        True when the finite entries of every row are equal

    Raises:
        ValueError: if log_scores is not 2D or contains a positive infinity
    """
    if log_scores.ndim != 2:
        raise ValueError(f"log_scores must be 2D, got shape {log_scores.shape}")
    if np.any(log_scores == np.inf):
        raise ValueError("log_scores must not contain a positive infinity")
    for row in log_scores:
        finite = row[np.isfinite(row)]
        if finite.size and np.ptp(finite) != 0.0:
            return False
    return True


def fit_inverse_temperature(
    log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray
) -> float:
    """Fit scalar inverse temperature beta > 0 maximizing recovered information.

    Off-policy decoders (paraphrases or mismatched models) often produce sharp, miscalibrated
    log-likelihoods whose KL penalty drives raw G(q) negative. Scaling by a single held-out
    beta separates genuine information from overconfidence.

    Args:
        log_scores: (S, |H|) finite log likelihoods in nats
        true_index: (S,) index of the true hypothesis for each sample
        log_prior: (|H|,) log p(h)

    Returns:
        Fitted inverse temperature beta in [exp(-9.2), exp(2.3)]
    """
    if log_scores.ndim != 2 or log_scores.shape[0] != true_index.shape[0]:
        raise ValueError(
            f"log_scores {log_scores.shape} does not align with {true_index.shape[0]} samples"
        )
    if log_scores.shape[0] == 0:
        raise ValueError("log_scores must contain at least one sample")
    if log_scores.shape[1] != log_prior.shape[0]:
        raise ValueError(
            f"log_scores has {log_scores.shape[1]} hypotheses, prior has {log_prior.shape[0]}"
        )
    rows = np.arange(len(true_index))

    def nll(log_beta: float) -> float:
        beta = float(np.exp(log_beta))
        scaled = log_prior[None, :] + beta * log_scores
        log_z = logsumexp(scaled, axis=1)
        return float(-np.mean(scaled[rows, true_index] - log_z))

    lower, upper = LOG_BETA_BOUNDS
    result = minimize_scalar(nll, bounds=(lower, upper), method="bounded")
    if not result.success:
        raise RuntimeError(
            f"inverse-temperature fit did not converge: {result.message}"
        )
    if min(result.x - lower, upper - result.x) < 1e-3:
        log.warning(
            "inverse temperature pinned at the boundary, beta=%.3e; the scores are separable "
            "or carry no signal, so beta is unidentified and the scaled bits are not a "
            "calibrated measurement",
            float(np.exp(result.x)),
        )
    return float(np.exp(result.x))


def loto_temperature_scale(
    log_scores: np.ndarray,
    true_index: np.ndarray,
    log_prior: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, dict[int, float]]:
    """Leave-one-group-out temperature scaling (falls back to k-fold CV for one group).

    Args:
        log_scores: (S, |H|) finite log likelihoods in nats
        true_index: (S,) index of the true hypothesis for each sample
        log_prior: (|H|,) log p(h)
        groups: (S,) integer group (e.g. task) id per sample

    Returns:
        Out-of-fold scaled log likelihoods and per-group fitted inverse temperature beta
    """
    if log_scores.ndim != 2 or log_scores.shape[0] != true_index.shape[0]:
        raise ValueError(
            f"log_scores {log_scores.shape} does not align with {true_index.shape[0]} samples"
        )
    if groups.shape != (log_scores.shape[0],):
        raise ValueError(
            f"groups {groups.shape} does not align with {log_scores.shape[0]} samples"
        )
    if log_scores.shape[0] == 0:
        raise ValueError("log_scores must contain at least one sample")
    if log_scores.shape[1] != log_prior.shape[0]:
        raise ValueError(
            f"log_scores has {log_scores.shape[1]} hypotheses, prior has {log_prior.shape[0]}"
        )
    unique_groups = sorted(set(int(g) for g in groups))
    scaled = np.empty_like(log_scores, dtype=float)
    per_group_beta: dict[int, float] = {}

    if len(unique_groups) >= 2:
        for held in unique_groups:
            test = groups == held
            train = ~test
            beta = fit_inverse_temperature(
                log_scores[train], true_index[train], log_prior
            )
            scaled[test] = beta * log_scores[test]
            per_group_beta[held] = beta
    else:
        folds = min(5, len(true_index))
        if folds < 2:
            raise ValueError(
                "one group with one sample admits no held-out fit; beta would be fitted and "
                "applied on the same sample, which voids the cross-validation the bound needs"
            )
        indices = np.arange(len(true_index))
        fold_betas = []
        for fold in range(folds):
            test = (indices % folds) == fold
            train = ~test
            beta = fit_inverse_temperature(
                log_scores[train], true_index[train], log_prior
            )
            scaled[test] = beta * log_scores[test]
            fold_betas.append(beta)
        per_group_beta[unique_groups[0]] = float(np.mean(fold_betas))

    return scaled, per_group_beta
