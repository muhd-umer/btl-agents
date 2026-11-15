from __future__ import annotations

import numpy as np


def bits_per_token(information: float, token_counts: np.ndarray) -> float:
    """Information recovered per token spent, the quantity the token cost trades against.

    Args:
        information: recovered information in bits
        token_counts: per-message lengths in tokens

    Returns:
        Bits per token

    Raises:
        ValueError: if the mean message length is not positive
    """
    mean_length = float(np.mean(token_counts))
    if mean_length <= 0:
        raise ValueError("cannot divide information by a zero mean message length")
    return information / mean_length
