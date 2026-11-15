from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

NATS_PER_BIT = np.log(2.0)


@dataclass(frozen=True)
class Information:
    bits: float
    ruled_out: float


def recovered_information(log_scores: np.ndarray, true_index: np.ndarray, log_prior: np.ndarray) -> Information:
    """The information in bits a receiver recovers about the sender's briefing.

    This is G(q) = E[log2 q(H | M) - log2 p(H)], the extra probability the posterior places on
    the true briefing. Substituting the exact decoder's likelihood reduces it to Eq. 2, so the
    same estimator serves all three receivers and the differences between them are exactly the
    pragmatic and form gains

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
        raise ValueError(f"log_scores {log_scores.shape} does not align with {true_index.shape[0]} samples")
    if log_scores.shape[1] != log_prior.shape[0]:
        raise ValueError(f"log_scores has {log_scores.shape[1]} hypotheses, prior has {log_prior.shape[0]}")

    rows = np.arange(log_scores.shape[0])
    truth = log_scores[rows, true_index]
    marginal = logsumexp(log_prior[None, :] + log_scores, axis=1)
    alive = np.isfinite(truth)
    if not alive.any():
        raise ZeroDivisionError("every sample ruled the true briefing out; G(q) is minus infinity throughout")
    return Information(
        bits=float(np.mean(truth[alive] - marginal[alive]) / NATS_PER_BIT),
        ruled_out=float(1.0 - alive.mean()),
    )


def gains(exact: float, literal: float) -> dict[str, float]:
    """Split a message's information into what is said and how it is said.

    Args:
        exact: I(H;M) in bits, from the exact decoder
        literal: I(H;L(M)) in bits, from the pragmatic literal receiver

    Returns:
        The pragmatic gain and the form gain, both in bits
    """
    return {"pragmatic_gain": literal, "form_gain": exact - literal}


def bits_per_token(information: float, token_counts: np.ndarray) -> float:
    mean_length = float(np.mean(token_counts))
    if mean_length <= 0:
        raise ValueError("cannot divide information by a zero mean message length")
    return information / mean_length
