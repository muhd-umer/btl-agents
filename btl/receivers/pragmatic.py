from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.receivers.base import fact_matrix
from btl.receivers.parse import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    MarginCalibration,
    Parser,
    fit_margin_calibration,
    hard_mention_logs,
    mention_logs,
    private_facts,
)
from btl.records import load_draws, save_draws
from btl.seeding import derive_seed, prompt_hash
from btl.types import Draw, Generation, Task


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


def _mix(log_stated, log_absent, if_stated, if_absent):
    """Marginalize a two-branch log likelihood over whether the fact was stated.

    Args:
        log_stated: log p(fact stated)
        log_absent: log p(fact not stated)
        if_stated: log likelihood given it was stated
        if_absent: log likelihood given it was not

    Returns:
        The marginal log likelihood
    """
    return np.logaddexp(log_stated + if_stated, log_absent + if_absent)


def _log_likelihood_components(
    mention: np.ndarray,
    recommendation_table: np.ndarray,
    stance_table: np.ndarray,
    log_stated: np.ndarray,
    log_absent: np.ndarray,
    recommendation: np.ndarray,
    stance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-block (M, |H|) log-likelihood matrices for mention, recommendation, stance."""
    hypotheses = mention.shape[0]
    options = stance_table.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        present, absent = np.log(mention), np.log1p(-mention)
        ll_mention = _mix(
            log_stated[:, None, :],
            log_absent[:, None, :],
            present[None, :, :],
            absent[None, :, :],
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
    mention_log_probs: tuple[np.ndarray, np.ndarray] | None = None,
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
        mention_log_probs: (log p(stated), log p(not stated)) from a calibrated read; when
            given, counts become expected counts and `stated` is ignored

    Returns:
        The counted tables and calibrated block weights
    """
    hypotheses, options, alpha = len(task.hypotheses), task.num_options, smoothing
    contains = fact_matrix(task)
    if mention_log_probs is None:
        log_stated, log_absent = hard_mention_logs(stated)
    else:
        log_stated, log_absent = mention_log_probs
    stated_prob = np.exp(log_stated)
    fact_counts = stated_prob.reshape(hypotheses, samples, -1).sum(1)
    p_in = (fact_counts + alpha) / (samples + 2 * alpha)
    absent = ~contains
    absent_draws = absent.sum(axis=0) * samples
    out_counts = (fact_counts * absent).sum(axis=0)
    denom_out = absent_draws + 2 * alpha
    p_out = (out_counts + alpha) / np.where(denom_out > 0, denom_out, 1.0)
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
            mention,
            rec_table,
            stance_table,
            log_stated,
            log_absent,
            recommendation,
            stance,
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

            stated_f = stated_prob
            contains_i = contains[true_h]
            p_in_i = p_in[true_h]
            p_in_loo = (fact_counts[true_h] - stated_f + alpha) / (
                samples - 1 + 2 * alpha
            )
            old_in = _mix(log_stated, log_absent, np.log(p_in_i), np.log1p(-p_in_i))
            new_in = _mix(log_stated, log_absent, np.log(p_in_loo), np.log1p(-p_in_loo))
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
            old_out = _mix(
                log_stated,
                log_absent,
                np.log(p_out[None, :]),
                np.log1p(-p_out[None, :]),
            )
            new_out = _mix(
                log_stated, log_absent, np.log(p_out_loo), np.log1p(-p_out_loo)
            )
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


def fit_draws_path(directory: Path, task: Task, transcript: Sequence[str]) -> Path:
    """Where one (task, transcript) pair's sender draws are stored.

    Args:
        directory: the store root
        task: the instance
        transcript: the dialogue the sender conditioned on

    Returns:
        The parquet path for that pair
    """
    stem = hashlib.blake2b(
        repr((task.digest, tuple(transcript))).encode(), digest_size=8
    ).hexdigest()
    return directory / f"{stem}.parquet"


def validate_fit_draws(
    directory: Path, model: str, max_tokens: int, seed: int, budget: int | None = None
) -> None:
    """Confirm a draw store was written under the sampling conditions about to reuse it.

    Draws are only interchangeable with freshly generated ones when the sender weights, the
    length cap and the run seed all match, and none of those are recoverable from the draws
    themselves. The prompt hash cannot stand in: two sizes of one model family share a
    tokenizer and so render identical prompts. The conditions are therefore recorded on first
    use and checked on every later one

    Args:
        directory: the store root, created if absent
        model: the sender model the draws were generated from
        max_tokens: the generation length cap
        seed: the run seed per-draw seeds are derived from
        budget: the word cap instructed in the prompt, which changes the prompt itself

    Raises:
        ValueError: if the store was written under different conditions
    """
    conditions = {
        "model": model,
        "max_tokens": max_tokens,
        "seed": seed,
        "budget": budget,
    }
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory / "conditions.json"
    if not stamp.exists():
        stamp.write_text(json.dumps(conditions, indent=2))
        return
    existing = json.loads(stamp.read_text())
    if existing != conditions:
        raise ValueError(
            f"{stamp} records {existing}, but this run uses {conditions}; point "
            f"pragmatic.fit_draws_dir at a fresh directory rather than mixing draws"
        )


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
        fit_draws_dir: Path | None = None,
        budget: int | None = None,
    ) -> None:
        self.backend = backend
        self.parser = parser
        self.max_tokens = max_tokens
        self.samples = samples
        self.smoothing = smoothing
        self.seed = seed
        self.calibrate = calibrate
        self.fit_draws_dir = fit_draws_dir
        self.budget = budget
        self._cache: dict[
            tuple[str, tuple[str, ...]], tuple[LiteralModel, MarginCalibration]
        ] = {}

    def read(self, task: Task, texts: Sequence[str], calibration: MarginCalibration):
        """Turn message texts into the fields the tables are fitted and scored on.

        Args:
            task: the instance
            texts: message texts
            calibration: the margin map fitted on this task's draws

        Returns:
            (log p(stated), log p(not stated)), recommendation codes, and stances
        """
        scores = self.parser.score(task, list(texts))
        return (
            mention_logs(calibration.log_odds(scores.margins)),
            scores.recommendation.argmax(axis=1),
            scores.stance.argmax(axis=2),
        )

    def fit_draws(self, task: Task, transcript: Sequence[str]) -> list[Draw]:
        """Draw `samples` messages from every hypothesis, reusing any already saved to disk.

        Seeds are derived from the draw index alone, so the first n of a larger saved set are
        exactly what a fresh n-sample fit would have produced. A store written at 64 therefore
        serves 16 and 32 as prefixes, and extending it regenerates only the new indices

        Args:
            task: the instance
            transcript: the dialogue so far, which the sender conditions on

        Returns:
            One Draw per (hypothesis, draw index), hypothesis-major and in draw order
        """
        hypotheses = len(task.hypotheses)
        path = None
        saved: dict[tuple[int, int], Draw] = {}
        if self.fit_draws_dir is not None:
            path = fit_draws_path(self.fit_draws_dir, task, transcript)
            if path.exists():
                saved = {(d.hypothesis, d.index): d for d in load_draws(path)}

        wanted = [(h, draw) for h in range(hypotheses) for draw in range(self.samples)]
        missing = [slot for slot in wanted if slot not in saved]
        if missing:
            tokenizer = self.backend.tokenizer()
            prefixes = {
                h: sender_prefix_ids(
                    tokenizer,
                    task,
                    task.hypothesis_text(h),
                    transcript,
                    budget=self.budget,
                )
                for h in sorted({h for h, _ in missing})
            }
            seeds = [
                derive_seed(
                    self.seed, "pragmatic", task.digest, tuple(transcript), h, draw
                )
                for h, draw in missing
            ]
            fresh = self.backend.generate(
                [prefixes[h] for h, _ in missing],
                max_tokens=self.max_tokens,
                seeds=seeds,
            )
            for (h, draw), seed, generation in zip(missing, seeds, fresh):
                saved[(h, draw)] = Draw(
                    task=-1,
                    kind="fit",
                    index=draw,
                    speaker=-1,
                    hypothesis=h,
                    seed=seed,
                    prompt_hash=prompt_hash(prefixes[h]),
                    generation=generation,
                )
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                save_draws(path, [saved[slot] for slot in sorted(saved)])

        return [saved[slot] for slot in wanted]

    def fitted(
        self, task: Task, transcript: Sequence[str]
    ) -> tuple[LiteralModel, MarginCalibration]:
        """Fit the margin map and q(l | h, w) from one pass over this task's draws.

        The draws come from hypotheses chosen here, so which facts each speaker held is known
        by construction, and the margin map needs no other label

        Args:
            task: the instance
            transcript: the dialogue so far, which the sender conditions on

        Returns:
            The fitted tables and the margin map they were counted under
        """
        key = (task.digest, tuple(transcript))
        if key in self._cache:
            return self._cache[key]

        drafts = [d.generation for d in self.fit_draws(task, transcript)]
        scores = self.parser.score(task, [draft.text for draft in drafts])
        membership = np.repeat(fact_matrix(task), self.samples, axis=0)
        calibration = fit_margin_calibration(scores.margins, membership)

        model = fit(
            None,
            scores.recommendation.argmax(axis=1),
            scores.stance.argmax(axis=2),
            task,
            self.samples,
            self.smoothing,
            calibrate=self.calibrate,
            mention_log_probs=mention_logs(calibration.log_odds(scores.margins)),
        )

        self._cache[key] = (model, calibration)
        return model, calibration

    def model(self, task: Task, transcript: Sequence[str]) -> LiteralModel:
        return self.fitted(task, transcript)[0]

    def log_likelihoods(
        self, task: Task, messages: Sequence[Generation], transcript: Sequence[str]
    ) -> np.ndarray:
        if not messages:
            return np.empty((0, len(task.hypotheses)), dtype=float)
        fitted, calibration = self.fitted(task, transcript)
        mention_log_probs, recommendation, stance = self.read(
            task, [message.text for message in messages], calibration
        )

        ll_mention, ll_rec, ll_stance = _log_likelihood_components(
            fitted.mention,
            fitted.recommendation,
            fitted.stance,
            *mention_log_probs,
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
