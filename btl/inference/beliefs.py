from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from btl.env.dialogue import transcript_lines
from btl.inference.posterior import agent_posterior
from btl.receivers.base import Receiver
from btl.types import Task, Utterance


def dialogue_log_likelihoods(
    task: Task, receiver: Receiver, utterances: Sequence[Utterance]
) -> dict[int, np.ndarray]:
    """Score every utterance in a dialogue against the history that preceded it.

    Args:
        task: the instance
        receiver: the observation model
        utterances: the dialogue in turn order

    Returns:
        Mapping from speaker index to a (num_messages, |H|) log-likelihood array
    """
    collected: dict[int, list[np.ndarray]] = defaultdict(list)
    for turn, utterance in enumerate(utterances):
        history = transcript_lines(utterances[:turn])
        collected[utterance.speaker].append(
            receiver.log_likelihoods(task, [utterance.generation], history)[0]
        )
    return {speaker: np.stack(scores) for speaker, scores in collected.items()}


def posteriors_from_likelihoods(
    task: Task,
    collected: dict[int, np.ndarray],
    inverse_temperature: float = 1.0,
) -> dict[int, np.ndarray]:
    """Combine per-speaker log-likelihoods into posteriors, optionally tempered by beta.

    Args:
        task: the instance
        collected: output of `dialogue_log_likelihoods`
        inverse_temperature: scalar beta multiplying log-likelihoods (1.0 for exact Bayes)

    Returns:
        One probability vector over H per agent, including agents that never spoke
    """
    posteriors = {}
    for agent in range(task.num_agents):
        if agent in collected:
            posteriors[agent] = agent_posterior(
                task.log_prior, inverse_temperature * collected[agent]
            )
        else:
            posteriors[agent] = np.exp(task.log_prior)
    return posteriors
