from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.controls import batch_invariance_err
from btl.env.dialogue import draws_to_utterances, validate_prompts
from btl.inference.beliefs import dialogue_log_likelihoods, posteriors_from_likelihoods
from btl.inference.posterior import (
    DegeneratePosterior,
    decision_regret,
    decisions_with_probs,
    team_decision_metrics,
)
from btl.lm.backend import VLLMBackend
from btl.metrics.cost import bits_per_token
from btl.metrics.information import (
    beta_unidentified,
    entropy_vs_log_loss,
    gains,
    is_scale_invariant,
    is_temperature_scalable,
    loto_temperature_scale,
    priors_match,
    ranking_metrics,
    recovered_information,
)
from btl.receivers.exact import ExactDecoder, retokenize_span
from btl.receivers.parse import LiteralParser
from btl.receivers.naive import NaiveLiteral
from btl.receivers.pragmatic import PragmaticLiteral, validate_fit_draws
from btl.records import (
    load_draws,
    load_tasks,
    read_sender_model,
    save_frame,
    save_metadata,
)
from btl.reporting import fmt

log = logging.getLogger("btl.measure")


def score_receiver_bits(
    log_scores: np.ndarray,
    truth: np.ndarray,
    log_prior: np.ndarray,
    lengths: np.ndarray,
) -> tuple[float | None, float, float | None]:
    """Compute recovered bits, ruled-out rate, and bits/token over surviving samples."""
    alive = np.isfinite(log_scores[np.arange(len(truth)), truth])
    try:
        information = recovered_information(log_scores, truth, log_prior)
        bits = information.bits
        ruled_out = information.ruled_out
        bpt = bits_per_token(bits, lengths[alive])
    except ZeroDivisionError:
        bits, ruled_out, bpt = None, 1.0, None
    return bits, ruled_out, bpt


def compute_task_gains(
    scores_by_receiver: dict[str, np.ndarray],
    measured: dict[str, float | None],
    truth: np.ndarray,
    log_prior: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute full-sample form gain plus exact additive decomposition on alive samples."""
    exact_bits = measured["exact_decoder"]
    literal_bits = measured["pragmatic_literal"]
    naive_bits = measured["naive_literal"]
    form_gain = (
        None
        if exact_bits is None or literal_bits is None
        else exact_bits - literal_bits
    )
    naive_scores = scores_by_receiver["naive_literal"]
    alive = np.isfinite(naive_scores[np.arange(len(truth)), truth])
    alive_samples = int(alive.sum())

    if naive_bits is None or not alive.any():
        return {
            "pragmatic_gain": None,
            "form_gain": form_gain,
            "matched_form_gain": None,
            "matched_exact_bits": None,
            "alive_samples": alive_samples,
        }
    if alive.all():
        if literal_bits is None:
            return {
                "pragmatic_gain": None,
                "form_gain": None,
                "matched_form_gain": None,
                "matched_exact_bits": exact_bits,
                "alive_samples": alive_samples,
            }
        if exact_bits is not None:
            split = gains(exact_bits, literal_bits, naive_bits)
            return {
                **split,
                "matched_form_gain": split["form_gain"],
                "matched_exact_bits": exact_bits,
                "alive_samples": alive_samples,
            }
        return {
            "pragmatic_gain": literal_bits - naive_bits,
            "form_gain": None,
            "matched_form_gain": None,
            "matched_exact_bits": None,
            "alive_samples": alive_samples,
        }

    try:
        matched_literal = recovered_information(
            scores_by_receiver["pragmatic_literal"][alive],
            truth[alive],
            log_prior,
        ).bits
    except ZeroDivisionError:
        matched_literal = None
    try:
        matched_exact_bits = recovered_information(
            scores_by_receiver["exact_decoder"][alive],
            truth[alive],
            log_prior,
        ).bits
    except ZeroDivisionError:
        matched_exact_bits = None

    pragmatic_gain = None if matched_literal is None else matched_literal - naive_bits
    matched_form_gain = (
        None
        if matched_exact_bits is None or matched_literal is None
        else matched_exact_bits - matched_literal
    )
    return {
        "pragmatic_gain": pragmatic_gain,
        "form_gain": form_gain,
        "matched_form_gain": matched_form_gain,
        "matched_exact_bits": matched_exact_bits,
        "alive_samples": alive_samples,
    }


def compute_pooled_gains(
    pooled_calibration: dict[str, dict],
) -> dict[str, float | None]:
    """Compute raw and calibrated pooled gains from per-receiver calibration entries."""
    if not ({"exact_decoder", "pragmatic_literal"} <= pooled_calibration.keys()):
        return {}
    naive = pooled_calibration.get("naive_literal", {})
    exact_raw = pooled_calibration["exact_decoder"]["raw_bits"]
    exact_cal = pooled_calibration["exact_decoder"]["calibrated_bits"]
    prag_raw = pooled_calibration["pragmatic_literal"]["raw_bits"]
    prag_cal = pooled_calibration["pragmatic_literal"]["calibrated_bits"]
    exact_id = pooled_calibration["exact_decoder"].get("calibrated_bits_identified")
    prag_id = pooled_calibration["pragmatic_literal"].get("calibrated_bits_identified")

    def difference(left: float | None, right: float | None) -> float | None:
        return None if left is None or right is None else left - right

    return {
        "raw_form_gain": difference(exact_raw, prag_raw),
        "exact_raw_minus_pragmatic_cal": difference(exact_raw, prag_cal),
        "calibrated_form_gain": difference(exact_cal, prag_cal),
        "raw_pragmatic_gain": difference(prag_raw, naive.get("raw_bits")),
        "calibrated_pragmatic_gain": difference(prag_cal, naive.get("calibrated_bits")),
        "calibrated_form_gain_identified": difference(exact_id, prag_id),
        "calibrated_pragmatic_gain_identified": difference(
            prag_id, naive.get("calibrated_bits_identified")
        ),
    }


def build_receivers(
    cfg: DictConfig, backend: VLLMBackend, retokenize_exact: bool = False
) -> dict:
    parser = LiteralParser(backend)
    fit_draws_dir = (
        None
        if cfg.pragmatic.fit_draws_dir is None
        else Path(cfg.pragmatic.fit_draws_dir)
    )
    if fit_draws_dir is not None:
        validate_fit_draws(
            fit_draws_dir,
            model=cfg.engine.model,
            max_tokens=cfg.dialogue.max_tokens,
            seed=cfg.seed,
            budget=cfg.dialogue.budget,
        )
    available = {
        "naive_literal": lambda: NaiveLiteral(parser),
        "exact_decoder": lambda: ExactDecoder(
            backend, retokenize=retokenize_exact, budget=cfg.dialogue.budget
        ),
        "pragmatic_literal": lambda: PragmaticLiteral(
            backend,
            parser,
            max_tokens=cfg.dialogue.max_tokens,
            samples=cfg.pragmatic.samples,
            smoothing=cfg.pragmatic.smoothing,
            seed=cfg.seed,
            calibrate=cfg.pragmatic.calibrate,
            fit_draws_dir=fit_draws_dir,
            budget=cfg.dialogue.budget,
        ),
    }
    unknown = set(cfg.receivers) - set(available)
    if unknown:
        raise ValueError(
            f"unknown receivers {sorted(unknown)}; choose from {sorted(available)}"
        )
    return {name: available[name]() for name in cfg.receivers}


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.draws_dir is None:
        raise ValueError(
            "draws_dir is required; point it at an output directory written by experiments/sample.py"
        )
    source = Path(cfg.draws_dir)
    output = Path(HydraConfig.get().runtime.output_dir)

    tasks = load_tasks(source / "tasks.json")
    draws = load_draws(source / "draws.parquet")
    sender_model = read_sender_model(source)
    mismatched = sender_model is not None and sender_model != cfg.engine.model
    log.info("scoring %d draws over %d tasks from %s", len(draws), len(tasks), source)
    if mismatched:
        log.info(
            "model mismatch: sender=%s, decoder=%s; skipping prompt-hash check and retokenizing message text",
            sender_model,
            cfg.engine.model,
        )
        if {"naive_literal", "pragmatic_literal"} & set(cfg.receivers):
            log.warning(
                "running literal receivers under mismatched model %s; the margin map is "
                "refitted per task so no parser constant carries over, but the parse itself "
                "is this model's",
                cfg.engine.model,
            )

    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )
    receivers = build_receivers(cfg, backend, retokenize_exact=mismatched)

    probe = next(d for d in draws if d.kind == "estimator")
    probe_span = (
        retokenize_span(backend.tokenizer(), probe.generation)
        if mismatched
        else probe.generation.token_ids
    )
    noise_floor = batch_invariance_err(
        backend, tasks[probe.task], probe_span, budget=cfg.dialogue.budget
    )
    log.info(
        "noise floor: repeat rel err %.3e nats, one call per hypothesis %.3e nats",
        noise_floor["repeat_rel_err"],
        noise_floor["single_rel_err"],
    )

    likelihood_rows, dialogue_likelihood_rows, decision_rows, summary_rows = (
        [],
        [],
        [],
        [],
    )
    pooled_scores: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    pooled_truth: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    pooled_groups: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    pooled_lengths: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    dialogue_cache: dict[str, dict[int, dict[int, np.ndarray]]] = {
        name: {} for name in receivers
    }
    margin_calibration: dict[int, dict] = {}

    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        if not mismatched:
            validate_prompts(
                backend.tokenizer(), task, mine, budget=cfg.dialogue.budget
            )
        utterances = draws_to_utterances(mine)
        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        truth = np.array([d.hypothesis for d in samples])
        lengths = np.array([d.generation.tokens for d in samples])

        uninformed_chosen, uninformed_probs = decisions_with_probs(
            task, {i: np.exp(task.log_prior) for i in range(task.num_agents)}
        )
        prior_metrics = team_decision_metrics(task, uninformed_chosen, uninformed_probs)
        summary_rows.append(
            {
                "task": index,
                "receiver": "prior_only",
                "bits": 0.0,
                "ruled_out": 0.0,
                "bits_per_token": 0.0,
                "mean_message_tokens": float(np.mean(lengths)),
                "accuracy": prior_metrics["accuracy"],
                "unanimous_correct": prior_metrics["unanimous_correct"],
                "majority_correct": prior_metrics["majority_correct"],
                "mean_p_best": prior_metrics["mean_p_best"],
                "mean_regret": prior_metrics["mean_regret"],
                "posterior_collapsed": False,
                "scale_invariant": True,
                "calibrated_bits": 0.0,
                "calibrated_bits_per_token": 0.0,
                "beta": None,
                "beta_unidentified": None,
                "calibrated_accuracy": prior_metrics["accuracy"],
                "calibrated_unanimous_correct": prior_metrics["unanimous_correct"],
                "calibrated_majority_correct": prior_metrics["majority_correct"],
                "calibrated_mean_p_best": prior_metrics["mean_p_best"],
                "calibrated_mean_regret": prior_metrics["mean_regret"],
                "top1": None,
                "top5": None,
                "mean_rank": None,
            }
        )
        log.info(
            "task %d  %-18s accuracy %.2f  p(o*)=%.3f  regret=%.2f  (uninformed floor)",
            index,
            "prior_only",
            prior_metrics["accuracy"],
            prior_metrics["mean_p_best"],
            prior_metrics["mean_regret"],
        )

        measured = {}
        scores_by_receiver = {}
        for name, receiver in receivers.items():
            log_scores = receiver.log_likelihoods(
                task, [d.generation for d in samples], ()
            )
            scores_by_receiver[name] = log_scores
            pooled_scores[name].append(log_scores)
            pooled_truth[name].append(truth)
            pooled_groups[name].append(np.full(len(truth), index, dtype=int))
            pooled_lengths[name].append(lengths)
            for row, draw in enumerate(samples):
                likelihood_rows.append(
                    {
                        "task": index,
                        "sample": draw.index,
                        "receiver": name,
                        "hypothesis": draw.hypothesis,
                        "tokens": draw.generation.tokens,
                        "log_likelihoods": log_scores[row].tolist(),
                    }
                )

            bits, ruled_out, bpt = score_receiver_bits(
                log_scores, truth, task.log_prior, lengths
            )
            measured[name] = bits
            invariant = is_scale_invariant(log_scores)
            ranks = ranking_metrics(log_scores, truth)

            collected = dialogue_log_likelihoods(task, receiver, utterances)
            dialogue_cache[name][index] = collected
            seen_per_speaker: dict[int, int] = {}
            for turn, utterance in enumerate(utterances):
                msg_idx = seen_per_speaker.get(utterance.speaker, 0)
                seen_per_speaker[utterance.speaker] = msg_idx + 1
                dialogue_likelihood_rows.append(
                    {
                        "task": index,
                        "turn": turn,
                        "speaker": utterance.speaker,
                        "receiver": name,
                        "hypothesis": task.briefings[utterance.speaker],
                        "tokens": utterance.generation.tokens,
                        "log_likelihoods": collected[utterance.speaker][
                            msg_idx
                        ].tolist(),
                    }
                )
            try:
                posteriors = posteriors_from_likelihoods(task, collected)
                chosen, option_probs = decisions_with_probs(task, posteriors)
                dec_metrics = team_decision_metrics(task, chosen, option_probs)
                collapsed = False
            except DegeneratePosterior:
                chosen, option_probs, dec_metrics, collapsed = [], [], None, True
            raw_metrics = {
                key: None if dec_metrics is None else dec_metrics[key]
                for key in (
                    "accuracy",
                    "unanimous_correct",
                    "majority_correct",
                    "mean_p_best",
                    "mean_regret",
                )
            }

            for listener, (option, mass) in enumerate(zip(chosen, option_probs)):
                mass_list = [float(p) for p in mass]
                p_best = float(mass[task.best_option])
                regret = decision_regret(task, option)
                decision_rows.append(
                    {
                        "task": index,
                        "receiver": name,
                        "listener": listener,
                        "decision": option,
                        "best_option": task.best_option,
                        "correct": option == task.best_option,
                        "option_probs": mass_list,
                        "p_best_option": p_best,
                        "regret": regret,
                        "calibrated_decision": option if invariant else None,
                        "calibrated_correct": (
                            option == task.best_option if invariant else None
                        ),
                        "calibrated_option_probs": mass_list if invariant else None,
                        "calibrated_p_best_option": p_best if invariant else None,
                        "calibrated_regret": regret if invariant else None,
                    }
                )
            summary_rows.append(
                {
                    "task": index,
                    "receiver": name,
                    "bits": bits,
                    "ruled_out": ruled_out,
                    "bits_per_token": bpt,
                    "mean_message_tokens": float(np.mean(lengths)),
                    **raw_metrics,
                    "posterior_collapsed": collapsed,
                    "scale_invariant": invariant,
                    "calibrated_bits": bits if invariant else None,
                    "calibrated_bits_per_token": bpt if invariant else None,
                    "beta": None,
                    "beta_unidentified": None,
                    **{
                        f"calibrated_{key}": (value if invariant else None)
                        for key, value in raw_metrics.items()
                    },
                    "top1": ranks["top1"],
                    "top5": ranks["top5"],
                    "mean_rank": ranks["mean_rank"],
                }
            )
            log.info(
                "task %d  %-18s accuracy %s  p(o*)=%s  regret=%s  I=%s  %s  top1=%.1f%%  rank=%.2f%s",
                index,
                name,
                "collapsed" if collapsed else f"{dec_metrics['accuracy']:.2f}",
                "n/a" if collapsed else f"{dec_metrics['mean_p_best']:.3f}",
                "n/a" if collapsed else f"{dec_metrics['mean_regret']:.2f}",
                "n/a" if bits is None else f"{bits:.3f} bits",
                "n/a bits/token" if bpt is None else f"{bpt:.4f} bits/token",
                100.0 * ranks["top1"],
                ranks["mean_rank"],
                (
                    f"  (truth ruled out in {ruled_out:.0%} of samples)"
                    if ruled_out
                    else ""
                ),
            )

        if "pragmatic_literal" in receivers:
            _, calibration = receivers["pragmatic_literal"].fitted(task, ())
            dead = calibration.unidentified()
            margin_calibration[index] = {
                "slope": calibration.slope.tolist(),
                "offset": calibration.offset.tolist(),
                "rate_in": calibration.rate_in.tolist(),
                "rate_out": calibration.rate_out.tolist(),
                "argmax_in": calibration.argmax_in.tolist(),
                "argmax_out": calibration.argmax_out.tolist(),
                "spread": calibration.spread.tolist(),
                "unidentified": dead.tolist(),
            }
            rate_in = calibration.rate_in[~dead]
            rate_out = calibration.rate_out[~dead]
            log.info(
                "task %d  margin map over %d of %d facts  fitted in %s [%s, %s]  "
                "out %s [%s, %s]  |  parser argmax over %d draws  in %.3f  out %.4f",
                index,
                rate_in.size,
                dead.size,
                fmt(rate_in.mean() if rate_in.size else None, ".3f", "n/a"),
                fmt(rate_in.min() if rate_in.size else None, ".3f", "n/a"),
                fmt(rate_in.max() if rate_in.size else None, ".3f", "n/a"),
                fmt(rate_out.mean() if rate_out.size else None, ".4f", "n/a"),
                fmt(rate_out.min() if rate_out.size else None, ".4f", "n/a"),
                fmt(rate_out.max() if rate_out.size else None, ".4f", "n/a"),
                len(task.hypotheses) * receivers["pragmatic_literal"].samples,
                calibration.argmax_in.mean(),
                calibration.argmax_out.mean(),
            )

        if {"exact_decoder", "pragmatic_literal", "naive_literal"} <= measured.keys():
            split = compute_task_gains(
                scores_by_receiver, measured, truth, task.log_prior
            )
            for row in summary_rows:
                if row["task"] == index:
                    row.update(split)
            matched_suffix = ""
            if split["alive_samples"] < len(truth):
                matched_fg = (
                    "n/a"
                    if split["matched_form_gain"] is None
                    else f"{split['matched_form_gain']:.3f} bits"
                )
                matched_exact = (
                    "n/a"
                    if split["matched_exact_bits"] is None
                    else f"{split['matched_exact_bits']:.3f} bits"
                )
                matched_suffix = (
                    f"  (matched on {split['alive_samples']}/{len(truth)} alive samples: "
                    f"matched form gain {matched_fg}, matched exact {matched_exact})"
                )
            log.info(
                "task %d  pragmatic gain %s, form gain %s%s",
                index,
                (
                    "n/a"
                    if split["pragmatic_gain"] is None
                    else f"{split['pragmatic_gain']:.3f} bits"
                ),
                (
                    "n/a"
                    if split["form_gain"] is None
                    else f"{split['form_gain']:.3f} bits"
                ),
                matched_suffix,
            )
            for label, value in (
                ("pragmatic", split["pragmatic_gain"]),
                ("form", split["form_gain"]),
            ):
                if value is not None and value < 0.0:
                    log.warning(
                        "task %d  %s gain is %+.3f bits; a weaker observation model "
                        "outscored a stronger one",
                        index,
                        label,
                        value,
                    )

    if margin_calibration:
        live = [
            (rate_in, rate_out)
            for entry in margin_calibration.values()
            for rate_in, rate_out, dead in zip(
                entry["rate_in"], entry["rate_out"], entry["unidentified"]
            )
            if not dead
        ]
        total = sum(len(entry["slope"]) for entry in margin_calibration.values())
        argmax = np.array(
            [
                [np.mean(entry["argmax_in"]), np.mean(entry["argmax_out"])]
                for entry in margin_calibration.values()
            ]
        )
        log.info(
            "pooled  margin map over %d tasks, %d of %d facts identified: "
            "fitted in %s out %s  |  parser argmax in %.3f out %.4f",
            len(margin_calibration),
            len(live),
            total,
            fmt(float(np.mean([r for r, _ in live])) if live else None, ".3f", "n/a"),
            fmt(float(np.mean([r for _, r in live])) if live else None, ".4f", "n/a"),
            argmax[:, 0].mean(),
            argmax[:, 1].mean(),
        )

    def _mean_nonnull(rows_for_receiver: list[dict], key: str) -> float | None:
        values = [float(r[key]) for r in rows_for_receiver if r[key] is not None]
        return float(np.mean(values)) if values else None

    prior_rows = [row for row in summary_rows if row["receiver"] == "prior_only"]
    prior_baseline = {
        "num_tasks": len(tasks),
        "accuracy": _mean_nonnull(prior_rows, "accuracy"),
        "unanimous_accuracy": _mean_nonnull(prior_rows, "unanimous_correct"),
        "majority_accuracy": _mean_nonnull(prior_rows, "majority_correct"),
        "mean_p_best": _mean_nonnull(prior_rows, "mean_p_best"),
        "mean_regret": _mean_nonnull(prior_rows, "mean_regret"),
    }

    pooled_calibration: dict[str, dict] = {}
    pooled_gains: dict[str, float | None] = {}
    same_prior = priors_match([t.log_prior for t in tasks])
    if same_prior:
        shared_prior = tasks[0].log_prior
        row_lookup = {(row["task"], row["receiver"]): row for row in summary_rows}
        decision_lookup = {
            (row["task"], row["receiver"], row["listener"]): row
            for row in decision_rows
        }
        pooled_scaled: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        pinned_tasks: set[int] = set()
        for name in receivers:
            all_scores = np.concatenate(pooled_scores[name])
            all_truth = np.concatenate(pooled_truth[name])
            all_groups = np.concatenate(pooled_groups[name])
            all_lengths = np.concatenate(pooled_lengths[name])

            try:
                raw_info = recovered_information(all_scores, all_truth, shared_prior)
                raw_bits, ruled_out = raw_info.bits, raw_info.ruled_out
            except ZeroDivisionError:
                raw_bits, ruled_out = None, 1.0
            ranks = ranking_metrics(all_scores, all_truth)
            receiver_rows = [row_lookup[(index, name)] for index in range(len(tasks))]
            collapsed_tasks = int(
                sum(bool(r["posterior_collapsed"]) for r in receiver_rows)
            )
            raw_pooled = {
                "raw_accuracy": _mean_nonnull(receiver_rows, "accuracy"),
                "raw_unanimous_accuracy": _mean_nonnull(
                    receiver_rows, "unanimous_correct"
                ),
                "raw_majority_accuracy": _mean_nonnull(
                    receiver_rows, "majority_correct"
                ),
                "raw_mean_p_best": _mean_nonnull(receiver_rows, "mean_p_best"),
                "raw_mean_regret": _mean_nonnull(receiver_rows, "mean_regret"),
            }
            alive = np.isfinite(all_scores[np.arange(len(all_truth)), all_truth])
            invariant = is_scale_invariant(all_scores)
            raw_bpt = (
                None
                if raw_bits is None
                else bits_per_token(raw_bits, all_lengths[alive])
            )

            entry: dict = {
                "samples": int(len(all_truth)),
                "num_tasks": len(tasks),
                "collapsed_tasks": collapsed_tasks,
                "raw_bits": raw_bits,
                "raw_bits_per_token": raw_bpt,
                "ruled_out": ruled_out,
                **raw_pooled,
                **ranks,
                "scale_invariant": invariant,
                "raw_entropy": None,
                "raw_log_loss": None,
                "beta_mean": None,
                "beta_min": None,
                "beta_max": None,
                "beta_unidentified": None,
                "per_task_beta": None,
                "calibrated_bits_identified": None,
                "calibrated_bits": raw_bits if invariant else None,
                "calibrated_bits_per_token": raw_bpt if invariant else None,
                "calibrated_entropy": None,
                "calibrated_log_loss": None,
                **{
                    key.replace("raw_", "calibrated_", 1): (
                        value if invariant else None
                    )
                    for key, value in raw_pooled.items()
                },
            }

            if invariant:
                pooled_scaled[name] = (all_scores, all_truth, all_groups)

            per_task_beta: dict[int, float] = {}
            if is_temperature_scalable(all_scores):
                raw_entropy, raw_log_loss = entropy_vs_log_loss(
                    all_scores, all_truth, shared_prior
                )
                scaled, per_task_beta = loto_temperature_scale(
                    all_scores, all_truth, shared_prior, all_groups
                )
                cal_info = recovered_information(scaled, all_truth, shared_prior)
                cal_entropy, cal_log_loss = entropy_vs_log_loss(
                    scaled, all_truth, shared_prior
                )

                for index, task in enumerate(tasks):
                    beta = per_task_beta[index]
                    mask = all_groups == index
                    task_cal_bits = recovered_information(
                        scaled[mask], all_truth[mask], task.log_prior
                    ).bits
                    row = row_lookup[(index, name)]
                    row["beta"] = beta
                    row["beta_unidentified"] = beta_unidentified(beta)
                    row["calibrated_bits"] = task_cal_bits
                    row["calibrated_bits_per_token"] = bits_per_token(
                        task_cal_bits, all_lengths[mask]
                    )
                    try:
                        cal_posteriors = posteriors_from_likelihoods(
                            task, dialogue_cache[name][index], inverse_temperature=beta
                        )
                        cal_chosen, cal_probs = decisions_with_probs(
                            task, cal_posteriors
                        )
                        cal_metrics = team_decision_metrics(task, cal_chosen, cal_probs)
                    except DegeneratePosterior:
                        cal_chosen, cal_probs, cal_metrics = [], [], None
                    for listener in range(task.num_agents):
                        dec_row = decision_lookup.get((index, name, listener))
                        if dec_row is not None:
                            if cal_chosen:
                                opt = cal_chosen[listener]
                                mass = cal_probs[listener]
                                dec_row["calibrated_decision"] = opt
                                dec_row["calibrated_correct"] = opt == task.best_option
                                dec_row["calibrated_option_probs"] = [
                                    float(p) for p in mass
                                ]
                                dec_row["calibrated_p_best_option"] = float(
                                    mass[task.best_option]
                                )
                                dec_row["calibrated_regret"] = decision_regret(
                                    task, opt
                                )
                            else:
                                dec_row["calibrated_decision"] = None
                                dec_row["calibrated_correct"] = None
                                dec_row["calibrated_option_probs"] = None
                                dec_row["calibrated_p_best_option"] = None
                                dec_row["calibrated_regret"] = None
                    row["calibrated_accuracy"] = (
                        None if cal_metrics is None else cal_metrics["accuracy"]
                    )
                    row["calibrated_unanimous_correct"] = (
                        None
                        if cal_metrics is None
                        else cal_metrics["unanimous_correct"]
                    )
                    row["calibrated_majority_correct"] = (
                        None if cal_metrics is None else cal_metrics["majority_correct"]
                    )
                    row["calibrated_mean_p_best"] = (
                        None if cal_metrics is None else cal_metrics["mean_p_best"]
                    )
                    row["calibrated_mean_regret"] = (
                        None if cal_metrics is None else cal_metrics["mean_regret"]
                    )

                betas = list(per_task_beta.values())
                pooled_scaled[name] = (scaled, all_truth, all_groups)
                entry.update(
                    {
                        "raw_entropy": raw_entropy,
                        "raw_log_loss": raw_log_loss,
                        "beta_mean": float(np.mean(betas)),
                        "beta_min": float(np.min(betas)),
                        "beta_max": float(np.max(betas)),
                        "beta_unidentified": int(
                            sum(beta_unidentified(b) for b in betas)
                        ),
                        "per_task_beta": {str(k): v for k, v in per_task_beta.items()},
                        "calibrated_bits": cal_info.bits,
                        "calibrated_bits_per_token": bits_per_token(
                            cal_info.bits, all_lengths
                        ),
                        "calibrated_entropy": cal_entropy,
                        "calibrated_log_loss": cal_log_loss,
                        "calibrated_accuracy": _mean_nonnull(
                            receiver_rows, "calibrated_accuracy"
                        ),
                        "calibrated_unanimous_accuracy": _mean_nonnull(
                            receiver_rows, "calibrated_unanimous_correct"
                        ),
                        "calibrated_majority_accuracy": _mean_nonnull(
                            receiver_rows, "calibrated_majority_correct"
                        ),
                        "calibrated_mean_p_best": _mean_nonnull(
                            receiver_rows, "calibrated_mean_p_best"
                        ),
                        "calibrated_mean_regret": _mean_nonnull(
                            receiver_rows, "calibrated_mean_regret"
                        ),
                    }
                )
            pinned = [
                index
                for index, beta in per_task_beta.items()
                if beta_unidentified(beta)
            ]
            pinned_tasks.update(pinned)
            if pinned:
                log.warning(
                    "%s: held-out tilt on the search bound for task(s) %s, fitted on "
                    "separable scores; its calibrated bits are the bound, not a measurement",
                    name,
                    ", ".join(str(index) for index in sorted(pinned)),
                )
            log.info(
                "pooled  %-18s raw %s -> cal %s bits (LOTO beta %s)  acc %s -> %s  "
                "unan %s -> %s  maj %s -> %s  p(o*) %s -> %s  regret %s -> %s  "
                "top1 %.1f%%  rank %.2f",
                name,
                fmt(entry["raw_bits"], "+.3f", "n/a"),
                fmt(entry["calibrated_bits"], "+.3f", "n/a"),
                fmt(entry["beta_mean"], ".3f", "n/a"),
                fmt(entry["raw_accuracy"], ".2f", "n/a"),
                fmt(entry["calibrated_accuracy"], ".2f", "n/a"),
                fmt(entry["raw_unanimous_accuracy"], ".2f", "n/a"),
                fmt(entry["calibrated_unanimous_accuracy"], ".2f", "n/a"),
                fmt(entry["raw_majority_accuracy"], ".2f", "n/a"),
                fmt(entry["calibrated_majority_accuracy"], ".2f", "n/a"),
                fmt(entry["raw_mean_p_best"], ".3f", "n/a"),
                fmt(entry["calibrated_mean_p_best"], ".3f", "n/a"),
                fmt(entry["raw_mean_regret"], ".2f", "n/a"),
                fmt(entry["calibrated_mean_regret"], ".2f", "n/a"),
                100.0 * ranks["top1"],
                ranks["mean_rank"],
            )
            pooled_calibration[name] = entry

        for name, (values, truth, groups) in pooled_scaled.items():
            keep = ~np.isin(groups, sorted(pinned_tasks))
            pooled_calibration[name]["calibrated_bits_identified"] = (
                recovered_information(values[keep], truth[keep], shared_prior).bits
                if keep.any()
                else None
            )

        pooled_gains = compute_pooled_gains(pooled_calibration)
        if pinned_tasks and pooled_gains:
            log.warning(
                "pooled  form_gain cal=%s  pragmatic_gain cal=%s  (bits, dropping "
                "task(s) %s whose tilt sat on the search bound)",
                fmt(pooled_gains.get("calibrated_form_gain_identified"), "+.3f", "n/a"),
                fmt(
                    pooled_gains.get("calibrated_pragmatic_gain_identified"),
                    "+.3f",
                    "n/a",
                ),
                ", ".join(str(index) for index in sorted(pinned_tasks)),
            )
        if pooled_gains:
            log.info(
                "pooled  form_gain raw=%s  exact_raw-prag_cal=%s  cal=%s  |  "
                "pragmatic_gain raw=%s  cal=%s  (bits)",
                fmt(pooled_gains["raw_form_gain"], "+.3f", "n/a"),
                fmt(pooled_gains["exact_raw_minus_pragmatic_cal"], "+.3f", "n/a"),
                fmt(pooled_gains["calibrated_form_gain"], "+.3f", "n/a"),
                fmt(pooled_gains["raw_pragmatic_gain"], "+.3f", "n/a"),
                fmt(pooled_gains["calibrated_pragmatic_gain"], "+.3f", "n/a"),
            )

    save_frame(output / "likelihoods.parquet", likelihood_rows)
    save_frame(output / "dialogue_likelihoods.parquet", dialogue_likelihood_rows)
    save_frame(output / "decisions.parquet", decision_rows)
    save_frame(output / "summary.parquet", summary_rows)
    save_metadata(
        output / "metadata.json",
        {
            "draws_dir": str(source),
            "sender_model": sender_model,
            "model": cfg.engine.model,
            "mismatched": mismatched,
            "parser": LiteralParser.name,
            "enforce_eager": cfg.engine.enforce_eager,
            "batch_invariant": cfg.engine.batch_invariant,
            "noise_floor_nats": noise_floor,
            "prior_baseline": prior_baseline,
            "margin_calibration": {
                str(index): entry for index, entry in margin_calibration.items()
            },
            "pooled_calibration": pooled_calibration,
            "pooled_gains": pooled_gains,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output)


if __name__ == "__main__":
    main()
