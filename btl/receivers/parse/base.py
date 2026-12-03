from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from btl.types import Task

STANCES = ("against", "neutral", "for")
NO_RECOMMENDATION = -1


@dataclass(frozen=True)
class Literal:
    """What a message says on its face, with nothing read between the lines.

    Attributes:
        facts: one flag per private-pool fact, True where the message states it
        recommendation: index of the option the message advocates, or NO_RECOMMENDATION
        stances: index into STANCES for each option
    """

    facts: tuple[bool, ...]
    recommendation: int
    stances: tuple[int, ...]


class Parser(Protocol):
    name: str

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]: ...


def private_facts(task: Task) -> tuple[int, ...]:
    """Fact indices a briefing can contain, which is what the literal content has to resolve.

    Restating a public fact says nothing about h, so F_0 is excluded from the literal space

    Args:
        task: the instance

    Returns:
        Fact indices outside F_0, in pool order
    """
    shared = set(task.shared)
    return tuple(index for index in range(len(task.facts)) if index not in shared)


def mention_logs(log_odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both branches of a calibrated mention probability, in logs.

    Each branch is taken from the log odds directly rather than through the probability, which
    keeps a confident read finite instead of sending one branch to minus infinity

    Args:
        log_odds: (M, |P|) calibrated log odds that each fact was stated, in nats

    Returns:
        log p(stated) and log p(not stated), each (M, |P|)
    """
    log_odds = np.asarray(log_odds, dtype=float)
    return -np.logaddexp(0.0, -log_odds), -np.logaddexp(0.0, log_odds)


@dataclass(frozen=True)
class MarginCalibration:
    """Map from a parser margin to the log odds that the message stated the fact.

    A margin is an uncalibrated score, so the map carries a gain and a shift and both are
    fitted. The family holds every fixed cut as its large-slope limit

    Attributes:
        slope: (|P|,) per-fact scaling of the margin
        offset: (|P|,) per-fact shift in nats
        rate_in: (|P|,) fitted rate a holder states the fact at
        rate_out: (|P|,) fitted rate a non-holder states it at
        argmax_in: (|P|,) share of holder draws the parser's sign read as stating the fact
        argmax_out: (|P|,) share of non-holder draws it read that way, fitted on nothing
        spread: (|P|,) range the fitted log odds covered over the calibration draws
    """

    slope: np.ndarray
    offset: np.ndarray
    rate_in: np.ndarray
    rate_out: np.ndarray
    argmax_in: np.ndarray
    argmax_out: np.ndarray
    spread: np.ndarray

    def unidentified(self, atol: float = 1e-3) -> np.ndarray:
        """Which facts the margin never moved, leaving their fitted rates arbitrary.

        A slope fitted to zero ignores the margin, so the mention probability is a constant
        and p(held | margin) is the prior whichever rates are paired with it. The receiver
        reads nothing from such a fact, which is the right way to fail, but its rate_in and
        rate_out are then a point on a flat ridge rather than an estimate

        Args:
            atol: smallest log-odds range, in nats, that counts as a live map

        Returns:
            A boolean (|P|,) array, True where the fact carries no fitted signal
        """
        return np.asarray(self.spread) < atol

    def log_odds(self, margins: np.ndarray) -> np.ndarray:
        """Map raw margins onto calibrated log odds that the fact was stated.

        Args:
            margins: (M, |P|) parser log odds in nats

        Returns:
            An array of the same shape, in nats
        """
        margins = np.asarray(margins, dtype=float)
        if margins.ndim != 2 or margins.shape[1] != self.slope.shape[0]:
            raise ValueError(
                f"margins {margins.shape} do not match a calibration of "
                f"{self.slope.shape[0]} facts"
            )
        return self.slope[None, :] * margins + self.offset[None, :]


def _fact_calibration(
    margins: np.ndarray, membership: np.ndarray, prior: float
) -> tuple[float, float, float, float]:
    """Joint maximum likelihood for one fact's margin map and its two mention rates.

    Whether a message stated the fact is never observed, but whether its speaker held it is.
    A holder states it at rate_in and a non-holder at rate_out, which makes p(held | margin) a
    function of all four and identifies them from membership alone. The two rates are what
    keep the map pointed at the mention event, a silent holder being a holder all the same.
    rate_out sits below rate_in by construction, ruling out the mirrored solution

    Args:
        margins: (N,) parser log odds for one fact
        membership: (N,) whether each draw's speaker held it
        prior: fraction of hypotheses containing it

    Returns:
        slope, offset, rate_in and rate_out

    Raises:
        RuntimeError: if no restart converges
    """

    def unpack(theta: np.ndarray) -> tuple[float, float, float, float]:
        slope, offset, gap, out = theta
        rate_out = float(expit(out))
        return slope, offset, rate_out + (1.0 - rate_out) * float(expit(gap)), rate_out

    def nll(theta: np.ndarray) -> float:
        slope, offset, rate_in, rate_out = unpack(theta)
        stated = expit(slope * margins + offset)
        held = prior * (rate_in * stated + (1.0 - rate_in) * (1.0 - stated))
        other = (1.0 - prior) * (rate_out * stated + (1.0 - rate_out) * (1.0 - stated))
        posterior = np.clip(held / (held + other), 1e-12, 1.0 - 1e-12)
        return -float(
            np.mean(
                membership * np.log(posterior)
                + (1.0 - membership) * np.log1p(-posterior)
            )
        )

    best = None
    for start in ([1.0, 0.0, 0.5, -3.0], [0.3, 0.0, 2.0, -2.0], [3.0, 0.0, 0.0, -4.0]):
        result = minimize(
            nll,
            np.array(start),
            method="L-BFGS-B",
            bounds=[(0.0, None), (None, None), (-12.0, 12.0), (-12.0, 12.0)],
        )
        if result.success and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError("no margin-calibration restart converged for this fact")
    return unpack(best.x)


def fit_margin_calibration(
    margins: np.ndarray, membership: np.ndarray
) -> MarginCalibration:
    """Fit the margin map per fact on draws whose briefings are known by construction.

    Args:
        margins: (N, |P|) parser log odds over the calibration draws
        membership: (N, |P|) whether the speaker of each draw held each fact

    Returns:
        The fitted per-fact map, carrying the parser's own mention rates alongside it

    Raises:
        ValueError: on a shape mismatch, an empty draw set, or a fact every draw shares
    """
    margins = np.asarray(margins, dtype=float)
    membership = np.asarray(membership, dtype=bool)
    if margins.shape != membership.shape:
        raise ValueError(
            f"margins {margins.shape} do not align with membership {membership.shape}"
        )
    if margins.ndim != 2 or margins.shape[0] == 0:
        raise ValueError("margin calibration needs at least one draw")

    facts = margins.shape[1]
    fitted = np.empty((facts, 4))
    spread = np.empty(facts)
    stated = margins > 0.0
    argmax_in = np.empty(facts)
    argmax_out = np.empty(facts)
    for fact in range(facts):
        held = membership[:, fact]
        if held.all() or not held.any():
            which = "every" if held.all() else "no"
            raise ValueError(
                f"fact {fact} is held by {which} calibration draw, so its margin carries no "
                "membership signal to fit"
            )
        fitted[fact] = _fact_calibration(
            margins[:, fact], held.astype(float), float(held.mean())
        )
        spread[fact] = float(np.ptp(fitted[fact, 0] * margins[:, fact]))
        argmax_in[fact] = float(stated[held, fact].mean())
        argmax_out[fact] = float(stated[~held, fact].mean())
    return MarginCalibration(
        slope=fitted[:, 0],
        offset=fitted[:, 1],
        rate_in=fitted[:, 2],
        rate_out=fitted[:, 3],
        argmax_in=argmax_in,
        argmax_out=argmax_out,
        spread=spread,
    )


def hard_mention_logs(stated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same pair for a parse read off the argmax, where every fact is certain.

    Args:
        stated: boolean (M, |P|) parses

    Returns:
        log p(stated) and log p(not stated), each 0 or -inf
    """
    stated = np.asarray(stated, dtype=bool)
    log_stated = np.where(stated, 0.0, -np.inf)
    return log_stated, np.where(stated, -np.inf, 0.0)


def stated_facts(
    literals: Sequence[Literal], num_facts: int | None = None
) -> np.ndarray:
    """The fact-mention part of the literal content, which is all the naive receiver reads.

    Args:
        literals: parsed messages
        num_facts: number of private facts; preserves a 2D shape when `literals` is empty

    Returns:
        A boolean (len(literals), |P|) array
    """
    if not literals and num_facts is not None:
        return np.empty((0, num_facts), dtype=bool)
    return np.array([literal.facts for literal in literals], dtype=bool)


def validate(literal: Literal, task: Task) -> Literal:
    """Reject a parse that cannot describe this task.

    Args:
        literal: a candidate parse
        task: the instance

    Returns:
        The literal unchanged

    Raises:
        ValueError: on a wrong field length or an out-of-range option index
    """
    if len(literal.facts) != len(private_facts(task)):
        raise ValueError(
            f"parse has {len(literal.facts)} fact flags, task has {len(private_facts(task))}"
        )
    if len(literal.stances) != task.num_options:
        raise ValueError(
            f"parse has {len(literal.stances)} stances, task has {task.num_options} options"
        )
    if (
        literal.recommendation != NO_RECOMMENDATION
        and not 0 <= literal.recommendation < task.num_options
    ):
        raise ValueError(
            f"parse recommends option {literal.recommendation}, out of range"
        )
    if any(not 0 <= stance < len(STANCES) for stance in literal.stances):
        raise ValueError(f"parse has a stance outside {STANCES}")
    return literal
