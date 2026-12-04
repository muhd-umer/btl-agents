from __future__ import annotations

import numpy as np

MISSING = "—"


def fmt(value: float | None, spec: str = ".3f", fallback: str = MISSING) -> str:
    """Render a metric for a console table, leaving absent ones visibly absent.

    Args:
        value: the metric, or None where it could not be computed
        spec: format spec for a present value
        fallback: what to show for a missing or nan value

    Returns:
        The formatted cell
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return fallback
    return format(value, spec)


VERDICT_LABEL = {"rule": "rule wins", "tie": "tie", "always": "always-speak wins"}


def verdict(reward: float | None, reference: float | None) -> str | None:
    """Compare a priced arm against always-speak, keeping a tie distinct from a loss.

    Args:
        reward: the rule's mean reward on this arm, or None on a subsidised arm
        reference: always-speak's reward at the same price

    Returns:
        "rule", "tie" or "always", or None where there is nothing to compare
    """
    if reward is None or reference is None:
        return None
    if reward > reference:
        return "rule"
    return "tie" if reward == reference else "always"
