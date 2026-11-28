from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.receivers.base import fact_matrix
from btl.receivers.parse import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    Parser,
    private_facts,
)
from btl.seeding import derive_seed
from btl.types import Generation, Task


@dataclass(frozen=True)
class LiteralModel:
    """Estimated q(l | h), one table per literal field.

    Attributes:
        mention: (|H|, |P|) probability that each private fact is stated
        recommendation: (|H|, K + 1) distribution over recommended options, last entry none
        stance: (|H|, K, |STANCES|) distribution over the stance taken on each option
        weights: (w_mention, w_rec, w_stance) calibrated block weights in [0, 1]
    """

    mention: np.ndarray
    recommendation: np.ndarray
    stance: np.ndarray
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _log_likelihood_components(
    mention: np.ndarray,
    recommendation_table: np.ndarray,
    stance_table: np.ndarray,
    stated: np.ndarray,
    recommendation: np.ndarray,
    stance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-block (M, |H|) log-likelihood matrices for mention, recommendation, stance."""
    hypotheses = mention.shape[0]
    options = stance_table.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        present, absent = np.log(mention), np.log1p(-mention)
        ll_mention = np.where(
            stated[:, None, :], present[None, :, :], absent[None, :, :]
        ).sum(axis=2)
        ll_rec = np.log(recommendation_table.T[recommendation])
        ll_stance = np.zeros((len(recommendation), hypotheses), dtype=float)
        for option in range(options):
            ll_stance += np.log(stance_table[:, option, :].T[stance[:, option]])
    return ll_mention, ll_rec, ll_stance


def fit(
    stated: np.ndarray,
    recommendation: np.ndarray,
    stance: np.ndarray,
    task: Task,
    samples: int,
    smoothing: float,
    calibrate: bool = True,
) -> LiteralModel:
    """Tabulate q(l | h, w), counting each field separately for every hypothesis.

    The mention table holds p_in = p(state f | f in h) per cell, and a per-fact pooled
    p_out[f] = p(state f | f not in h) wherever the hypothesis does not contain fact f, since a
    sender states an unbriefed fact by hallucinating or by the parser misreading at fact-specific
    rates. When `calibrate=True`, exact leave-one-out self-calibration fits non-negative block
    weights in [0, 1]^3 on the simulated draws to counteract Naive Bayes double-counting and
    finite-sample overconfidence.

    Args:
        stated: (|H| * samples, |P|) which facts each draw stated, hypothesis-major
        recommendation: (|H| * samples,) recommended option, K meaning none
        stance: (|H| * samples, K) stance taken on each option
        task: the instance
        samples: draws per hypothesis
        smoothing: additive prior on each count
        calibrate: whether to fit LOO block weights on the simulated draws

    Returns:
        The counted tables and calibrated block weights
    """
    hypotheses, options, alpha = len(task.hypotheses), task.num_options, smoothing
    contains = fact_matrix(task)
    fact_counts = stated.reshape(hypotheses, samples, -1).sum(1)
    p_in = (fact_counts + alpha) / (samples + 2 * alpha)
    absent = ~contains
    absent_draws = absent.sum(axis=0) * samples
    out_counts = (fact_counts * absent).sum(axis=0)
    denom_out = absent_draws + 2 * alpha
    p_out = np.where(
        denom_out > 0,
        (out_counts + alpha) / np.where(denom_out > 0, denom_out, 1.0),
        0.5,
    )
    mention = np.where(contains, p_in, p_out[None, :])

    rows = recommendation.reshape(hypotheses, samples)
    counts = np.stack(
        [(rows == code).sum(1) for code in range(options + 1)], axis=1
    ).astype(float)
    rec_table = (counts + alpha) / (samples + (options + 1) * alpha)

    block = stance.reshape(hypotheses, samples, options)
    stance_counts = np.stack(
        [(block == code).sum(1) for code in range(len(STANCES))], axis=2
    ).astype(float)
    stance_table = (stance_counts + alpha) / (samples + len(STANCES) * alpha)

    weights = (1.0, 1.0, 1.0)
    if calibrate and samples >= 2 and hypotheses >= 2:
        n = hypotheses * samples
        true_h = np.repeat(np.arange(hypotheses), samples)
        draw_idx = np.arange(n)

        ll_mention, ll_rec, ll_stance = _log_likelihood_components(
            mention, rec_table, stance_table, stated, recommendation, stance
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            p_rec_loo = (counts[true_h, recommendation] - 1.0 + alpha) / (
                samples - 1 + (options + 1) * alpha
            )
            ll_rec[draw_idx, true_h] = np.log(p_rec_loo)

            ll_stance_loo = np.zeros(n, dtype=float)
            for option in range(options):
                p_stance_loo = (
                    stance_counts[true_h, option, stance[:, option]] - 1.0 + alpha
                ) / (samples - 1 + len(STANCES) * alpha)
                ll_stance_loo += np.log(p_stance_loo)
            ll_stance[draw_idx, true_h] = ll_stance_loo

            stated_f = stated.astype(float)
            contains_i = contains[true_h]
            p_in_i = p_in[true_h]
            p_in_loo = (fact_counts[true_h] - stated_f + alpha) / (
                samples - 1 + 2 * alpha
            )
            old_in = np.where(stated, np.log(p_in_i), np.log1p(-p_in_i))
            new_in = np.where(stated, np.log(p_in_loo), np.log1p(-p_in_loo))
            delta_in = np.where(contains_i, new_in - old_in, 0.0).sum(axis=1)
            ll_mention[draw_idx, true_h] += delta_in

            absent_i = absent[true_h]
            denom_out_loo = absent_draws - 1 + 2 * alpha
            p_out_loo = np.where(
                denom_out_loo[None, :] > 0,
                (out_counts[None, :] - stated_f + alpha)
                / np.where(denom_out_loo[None, :] > 0, denom_out_loo[None, :], 1.0),
                0.5,
            )
            old_out = np.where(
                stated, np.log(p_out[None, :]), np.log1p(-p_out[None, :])
            )
            new_out = np.where(stated, np.log(p_out_loo), np.log1p(-p_out_loo))
            delta_out = np.where(absent_i, new_out - old_out, 0.0)
            ll_mention = ll_mention + delta_out @ absent.T.astype(float)

        if (
            np.all(np.isfinite(ll_mention))
            and np.all(np.isfinite(ll_rec))
            and np.all(np.isfinite(ll_stance))
        ):
            log_prior = task.log_prior
            components = np.stack([ll_mention, ll_rec, ll_stance], axis=0)
            comp_true = components[:, draw_idx, true_h]

            def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
                z = (
                    log_prior[None, :]
                    + w[0] * ll_mention
                    + w[1] * ll_rec
                    + w[2] * ll_stance
                )
                shift = z.max(axis=1, keepdims=True)
                exp_z = np.exp(z - shift)
                sum_exp = exp_z.sum(axis=1, keepdims=True)
                probs = exp_z / sum_exp
                lse = shift[:, 0] + np.log(sum_exp[:, 0])
                nll = float(np.mean(lse - z[draw_idx, true_h]))
                expected = np.einsum("nh,cnh->cn", probs, components)
                grad = np.mean(expected - comp_true, axis=1)
                return nll, grad

            result = minimize(
                objective,
                x0=np.ones(3, dtype=float),
                method="L-BFGS-B",
                jac=True,
                bounds=[(0.0, 1.0)] * 3,
            )
            if np.all(np.isfinite(result.x)):
                clipped = np.clip(result.x, 0.0, 1.0)
                weights = (float(clipped[0]), float(clipped[1]), float(clipped[2]))

    return LiteralModel(
        mention=mention,
        recommendation=rec_table,
        stance=stance_table,
        weights=weights,
    )


def encode(
    literals: Sequence[Literal], task: Task
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split parsed messages into the three field arrays the model is fitted on.

    Args:
        literals: parsed messages
        task: the instance

    Returns:
        Fact flags (M, |P|), recommendation codes (M,) with K meaning none, stances (M, K)
    """
    if not literals:
        return (
            np.empty((0, len(private_facts(task))), dtype=bool),
            np.empty((0,), dtype=int),
            np.empty((0, task.num_options), dtype=int),
        )
    facts = np.array([lit.facts for lit in literals], dtype=bool)
    recommendation = np.array(
        [
            (
                task.num_options
                if lit.recommendation == NO_RECOMMENDATION
                else lit.recommendation
            )
            for lit in literals
        ]
    )
    stance = np.array([lit.stances for lit in literals])
    return facts, recommendation, stance


class PragmaticLiteral:
    """O = p(l | h, w) for the literal content l = L(m), estimated by sampling the sender."""

    name = "pragmatic_literal"

    def __init__(
        self,
        backend: LMBackend,
        parser: Parser,
        max_tokens: int,
        samples: int = 16,
        smoothing: float = 0.5,
        seed: int = 0,
        calibrate: bool = True,
    ) -> None:
        self.backend = backend
        self.parser = parser
        self.max_tokens = max_tokens
        self.samples = samples
        self.smoothing = smoothing
        self.seed = seed
        self.calibrate = calibrate
        self._cache: dict[tuple[str, tuple[str, ...]], LiteralModel] = {}

    def model(self, task: Task, transcript: Sequence[str]) -> LiteralModel:
        """Fit q(l | h, w) by drawing `samples` messages from every hypothesis.

        Args:
            task: the instance
            transcript: the dialogue so far, which the sender conditions on

        Returns:
            The fitted tables
        """
        key = (task.digest, tuple(transcript))
        if key in self._cache:
            return self._cache[key]

        tokenizer = self.backend.tokenizer()
        hypotheses = len(task.hypotheses)
        prompts, seeds = [], []
        for h in range(hypotheses):
            prefix = sender_prefix_ids(
                tokenizer, task, task.hypothesis_text(h), transcript
            )
            for draw in range(self.samples):
                prompts.append(prefix)
                seeds.append(
                    derive_seed(
                        self.seed, "pragmatic", task.digest, tuple(transcript), h, draw
                    )
                )

        drafts = self.backend.generate(prompts, max_tokens=self.max_tokens, seeds=seeds)
        stated, recommendation, stance = encode(
            self.parser.parse(task, [draft.text for draft in drafts]), task
        )

        fitted = fit(
            stated,
            recommendation,
            stance,
            task,
            self.samples,
            self.smoothing,
            calibrate=self.calibrate,
        )

        self._cache[key] = fitted
        return fitted

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        if not messages:
            return np.empty((0, len(task.hypotheses)), dtype=float)
        fitted = self.model(task, transcript)
        stated, recommendation, stance = encode(
            self.parser.parse(task, [message.text for message in messages]), task
        )

        ll_mention, ll_rec, ll_stance = _log_likelihood_components(
            fitted.mention,
            fitted.recommendation,
            fitted.stance,
            stated,
            recommendation,
            stance,
        )
        w_mention, w_rec, w_stance = fitted.weights
        total = np.zeros((len(messages), len(task.hypotheses)), dtype=float)
        if w_mention:
            total = total + w_mention * ll_mention
        if w_rec:
            total = total + w_rec * ll_rec
        if w_stance:
            total = total + w_stance * ll_stance
        return total
