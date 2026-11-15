from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from btl.backend import Generation, LMBackend
from btl.metrics import Information, recovered_information
from btl.posterior import agent_posterior, decide
from btl.prompts import sender_prefix_ids
from btl.receivers import Receiver
from btl.tasks import Task


@dataclass(frozen=True)
class Utterance:
    speaker: int
    generation: Generation


def transcript_lines(utterances: Sequence[Utterance]) -> list[str]:
    return [f"Agent {u.speaker + 1}: {u.generation.text.strip()}" for u in utterances]


def run_dialogue(
    backend: LMBackend,
    task: Task,
    rounds: int,
    max_tokens: int,
    seed: int = 0,
) -> list[Utterance]:
    """Agents broadcast in a fixed order, each conditioning on everything said before it.

    Turns within a round cannot be batched, since every speaker sees the previous message.
    Speak/stop is not yet a decision: every agent speaks on every round

    Args:
        backend: the generation backend
        task: the instance
        rounds: number of rounds T
        max_tokens: per-message cap, the lever the token cost acts on
        seed: base seed; each turn offsets it so no two draws repeat

    Returns:
        The dialogue in turn order
    """
    tokenizer = backend.tokenizer()
    utterances: list[Utterance] = []
    for _ in range(rounds):
        for speaker in range(task.num_agents):
            prefix = sender_prefix_ids(
                tokenizer,
                task,
                task.hypothesis_text(task.briefings[speaker]),
                transcript_lines(utterances),
            )
            generation = backend.generate([prefix], max_tokens=max_tokens, seeds=[seed + len(utterances)])[0]
            utterances.append(Utterance(speaker=speaker, generation=generation))
    return utterances


def speaker_posteriors(task: Task, receiver: Receiver, utterances: Sequence[Utterance]) -> dict[int, np.ndarray]:
    """Posterior over each speaker's briefing after the whole dialogue.

    Every message is scored against the history that preceded it, so the likelihoods are the
    O(m^t | h, w_t) factors of Eq. 1. Briefings are drawn independently, so the joint posterior
    over h_-j is the product of these per-speaker terms and never has to be formed explicitly

    Args:
        task: the instance
        receiver: the observation model
        utterances: the dialogue in turn order

    Returns:
        One probability vector over H per agent, including agents that never spoke
    """
    collected: dict[int, list[np.ndarray]] = defaultdict(list)
    for turn, utterance in enumerate(utterances):
        history = transcript_lines(utterances[:turn])
        collected[utterance.speaker].append(
            receiver.log_likelihoods(task, [utterance.generation], history)[0]
        )

    posteriors = {}
    for agent in range(task.num_agents):
        if agent in collected:
            posteriors[agent] = agent_posterior(task.log_prior, np.stack(collected[agent]))
        else:
            posteriors[agent] = np.exp(task.log_prior)
    return posteriors


def decisions(task: Task, posteriors: dict[int, np.ndarray]) -> list[int]:
    return [decide(task, listener, posteriors)[0] for listener in range(task.num_agents)]


@dataclass(frozen=True)
class Draws:
    hypotheses: np.ndarray
    drafts: list[Generation]
    transcript: tuple[str, ...]

    @property
    def lengths(self) -> np.ndarray:
        return np.array([len(draft.token_ids) for draft in self.drafts])


def draw_samples(
    backend: LMBackend,
    task: Task,
    rng: np.random.Generator,
    samples: int,
    max_tokens: int,
    transcript: Sequence[str] = (),
    seed: int = 10_000,
) -> Draws:
    """Draw h ~ p and m ~ pi_theta(. | h), the sample set Eq. 2 averages over.

    The draws are independent of any dialogue the agents actually held: the estimate is an
    expectation over the generator prior, not over one realised conversation. Every receiver
    is then scored on this same set, so the gains between them are paired differences rather
    than differences between independent samples

    Args:
        backend: the generation backend
        task: the instance
        rng: source of the hypothesis draws
        samples: S in Eq. 2
        max_tokens: per-message cap
        transcript: the history to condition the senders on
        seed: base sampling seed, offset per draw so the samples are independent

    Returns:
        The drawn hypothesis indices and the message sampled from each
    """
    tokenizer = backend.tokenizer()
    drawn = rng.choice(len(task.hypotheses), size=samples, replace=True, p=np.exp(task.log_prior))
    prompts = [
        sender_prefix_ids(tokenizer, task, task.hypothesis_text(int(h)), transcript) for h in drawn
    ]
    drafts = backend.generate(prompts, max_tokens=max_tokens, seeds=[seed + i for i in range(samples)])
    return Draws(hypotheses=drawn, drafts=drafts, transcript=tuple(transcript))


def measure_information(receiver: Receiver, task: Task, draws: Draws) -> Information:
    """What a receiver recovers from a fixed sample set.

    Args:
        receiver: the observation model under test
        task: the instance
        draws: the shared sample set

    Returns:
        The information estimate in bits with the rate at which the truth was ruled out
    """
    log_scores = receiver.log_likelihoods(task, draws.drafts, draws.transcript)
    return recovered_information(log_scores, draws.hypotheses, task.log_prior)
