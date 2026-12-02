from __future__ import annotations

import numpy as np

from btl.types import Task


class DegeneratePosterior(RuntimeError):
    pass


def normalize(log_weights: np.ndarray) -> np.ndarray:
    """Turn unnormalized log weights into a probability vector.

    Args:
        log_weights: finite or -inf log weights over hypotheses

    Returns:
        Probabilities summing to one

    Raises:
        DegeneratePosterior: if every hypothesis was ruled out, which a 0/1 observation model
            can do whenever the sender misstates or hallucinates a fact
    """
    finite = log_weights[np.isfinite(log_weights)]
    if finite.size == 0:
        raise DegeneratePosterior("every hypothesis has zero posterior mass")
    shifted = np.exp(log_weights - finite.max())
    return shifted / shifted.sum()


def agent_posterior(log_prior: np.ndarray, log_likelihoods: np.ndarray) -> np.ndarray:
    """Posterior over one speaker's briefing given every message it has sent.

    Args:
        log_prior: (|H|,) log p(h)
        log_likelihoods: (num_messages, |H|) log O(m^t | h, w_t)

    Returns:
        A (|H|,) probability vector
    """
    return normalize(log_prior + log_likelihoods.sum(axis=0))


def decide(
    task: Task,
    listener: int,
    posteriors: dict[int, np.ndarray],
    max_combinations: int = 4_000_000,
) -> tuple[int, np.ndarray]:
    """Bayes-optimal option under the listener's posterior over its teammates' briefings.

    Implements o_hat = argmax_o sum_{h_-j} p(h_-j | h_j, w) 1[o*(h_j, h_-j) = o] by exact
    enumeration, which the task sizes permit. The listener's own briefing is known, not
    inferred, so it enters as a fixed part of the fact union

    Args:
        task: the instance
        listener: the deciding agent j
        posteriors: one (|H|,) probability vector per agent other than the listener
        max_combinations: refuse to enumerate beyond this many joint assignments

    Returns:
        The chosen option and the (K,) posterior mass over options

    Raises:
        ValueError: if a teammate's posterior is missing or the enumeration is too large
    """
    others = [i for i in range(task.num_agents) if i != listener]
    missing = [i for i in others if i not in posteriors]
    if missing:
        raise ValueError(f"no posterior supplied for agents {missing}")

    total = len(task.hypotheses) ** len(others)
    if total > max_combinations:
        raise ValueError(
            f"{total} joint assignments exceeds the {max_combinations} cap; reduce N or |H|"
        )

    masks = task.hypothesis_masks()
    base = task.shared_mask()
    base[list(task.hypotheses[task.briefings[listener]])] = True

    union = base[None, :]
    weight = np.ones(1)
    for agent in others:
        union = (union[:, None, :] | masks[None, :, :]).reshape(-1, len(task.facts))
        weight = (weight[:, None] * posteriors[agent][None, :]).reshape(-1)

    scores = task.option_scores(union)
    winners = scores == scores.max(axis=1, keepdims=True)
    share = winners / winners.sum(axis=1, keepdims=True)
    mass = weight @ share
    return int(mass.argmax()), mass


def decisions(task: Task, posteriors: dict[int, np.ndarray]) -> list[int]:
    return [
        decide(task, listener, posteriors)[0] for listener in range(task.num_agents)
    ]


def decisions_with_probs(
    task: Task, posteriors: dict[int, np.ndarray]
) -> tuple[list[int], list[np.ndarray]]:
    """Return each listener's Bayes-optimal choice and full posterior mass over options."""
    chosen: list[int] = []
    masses: list[np.ndarray] = []
    for listener in range(task.num_agents):
        option, mass = decide(task, listener, posteriors)
        chosen.append(option)
        masses.append(mass)
    return chosen, masses


def true_option_scores(task: Task) -> np.ndarray:
    """Pooled ground-truth score for each option under the shared facts and all briefings."""
    pooled = task.shared_mask()
    for briefing in task.briefings:
        pooled[list(task.hypotheses[briefing])] = True
    return task.option_scores(pooled)


def decision_regret(task: Task, option: int) -> float:
    """Score lost relative to the true best option under the pooled ground-truth facts."""
    scores = true_option_scores(task)
    return float(scores[task.best_option] - scores[option])


def team_decision_metrics(
    task: Task, chosen: list[int], option_probs: list[np.ndarray]
) -> dict[str, float | bool]:
    """Summarize individual and team decision quality for one task.

    Args:
        task: the instance
        chosen: each listener's option
        option_probs: each listener's (K,) posterior mass over options

    Returns:
        Per-agent accuracy, whether all and whether a strict majority chose the best option,
        and the mean posterior mass and mean regret over listeners
    """
    if len(chosen) != task.num_agents or len(option_probs) != task.num_agents:
        raise ValueError(
            f"expected {task.num_agents} decisions and option distributions, "
            f"got {len(chosen)} and {len(option_probs)}"
        )
    scores = true_option_scores(task)
    best = task.best_option
    hits = [option == best for option in chosen]
    regrets = [float(scores[best] - scores[option]) for option in chosen]
    p_best = [float(mass[best]) for mass in option_probs]
    return {
        "accuracy": float(np.mean(hits)),
        "unanimous_correct": bool(all(hits)),
        "majority_correct": bool(sum(hits) > task.num_agents / 2),
        "mean_p_best": float(np.mean(p_best)),
        "mean_regret": float(np.mean(regrets)),
    }
