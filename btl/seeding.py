from __future__ import annotations

import hashlib

SEED_RANGE = 2**31 - 1


def derive_seed(*parts: object) -> int:
    """A per-sample seed from the identity of the sample rather than from an offset.

    Offset arithmetic such as base + 10_000 * task + sample silently collides once any count
    exceeds its stride. Hashing the parts cannot collide by construction of the experiment

    Args:
        *parts: anything identifying the draw, for example (run_seed, "estimator", task, sample)

    Returns:
        A seed in [0, 2**31 - 1)
    """
    digest = hashlib.blake2b(
        "|".join(str(part) for part in parts).encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") % SEED_RANGE


def prompt_hash(token_ids: list[int]) -> str:
    """Digest of a prompt, stored with every draw so a re-score can prove it used the same prompt.

    Args:
        token_ids: the prompt token ids

    Returns:
        A 16-character hex digest
    """
    payload = ",".join(str(token) for token in token_ids).encode()
    return hashlib.blake2b(payload, digest_size=8).hexdigest()
