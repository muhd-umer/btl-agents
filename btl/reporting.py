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
