from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from btl.env.dialogue import transcript_lines
from btl.env.prompts import sender_prefix_ids
from btl.inference.posterior import (
    DegeneratePosterior,
    agent_posterior,
    decisions_with_probs,
)
from btl.lm.backend import LMBackend
from btl.receivers.base import Receiver
from btl.seeding import derive_seed
from btl.types import Generation, Task, Utterance


@dataclass(frozen=True)
class Decision:
    """One agent's SPEAK or STOP choice at one turn.

    Attributes:
        round_index: which round the choice was made in
        speaker: the agent choosing
        speak: whether it spoke
        voi: expected gain in team confidence from speaking, in probability
        expected_tokens: mean length of the simulated messages
        price: lam times expected_tokens, the bar voi had to clear
        collapsed_rollouts: simulations that left some listener with no belief
        confidence: team confidence at the state the choice was priced from, before this
            turn adds anything
        myopic_voi: the one-step value, kept alongside voi under a deeper lookahead so the
            two can be compared per turn; None when the rule was myopic to begin with
    """

    round_index: int
    speaker: int
    speak: bool
    voi: float
    expected_tokens: float
    price: float
    collapsed_rollouts: int
    confidence: float
    myopic_voi: float | None = None


@dataclass
class RolloutCache:
    """Sender draws and their scores, reused across lambda values and receivers.

    A turn is identified by the speaker and the transcript it follows, neither of which
    depends on lam, so two lambda values that produce the same prefix share every draw
    beneath it. Generations are receiver independent; scores are not

    Attributes:
        generations: (speaker, history) to the simulated messages
        scores: (receiver, speaker, history) to each message's log likelihoods
    """

    generations: dict[tuple[int, tuple[str, ...]], list[Generation]] = field(
        default_factory=dict
    )
    scores: dict[tuple[str, int, tuple[str, ...]], list[np.ndarray]] = field(
        default_factory=dict
    )

    def size(self) -> tuple[int, int]:
        return len(self.generations), len(self.scores)


def team_confidence(task: Task, posteriors: dict[int, np.ndarray]) -> float:
    """Expected reward of the team's current choices, before any token cost.

    Under the 0/1 reward each listener's expected utility is the posterior mass on the
    option it would pick, so the mean over listeners is E[1(o_hat = o*)] under the team's
    own beliefs. Ground truth never enters

    Args:
        task: the instance
        posteriors: one belief over H per agent

    Returns:
        A probability in [1/K, 1]
    """
    _, masses = decisions_with_probs(task, posteriors)
    return float(np.mean([float(mass.max()) for mass in masses]))


def _posteriors(
    task: Task, scored: dict[int, list[np.ndarray]]
) -> tuple[dict[int, np.ndarray], frozenset[int]]:
    """Beliefs from the messages heard so far, with silence carrying nothing.

    An agent whose own messages are jointly impossible under the observation model leaves
    the listeners nothing to place it with, so its messages are discarded and they fall
    back on the prior for it. Incoherent evidence is worthless, not catastrophic, and the
    rest of the team still counts. A sum of log likelihoods never recovers from a -inf, so
    such an agent stays muted for the rest of the dialogue

    Args:
        task: the instance
        scored: log likelihoods of the messages each agent has sent

    Returns:
        One belief over H per agent, and the agents whose messages were discarded
    """
    prior = np.exp(task.log_prior)
    posteriors: dict[int, np.ndarray] = {}
    muted: set[int] = set()
    for agent in range(task.num_agents):
        heard = scored.get(agent)
        if not heard:
            posteriors[agent] = prior
            continue
        try:
            posteriors[agent] = agent_posterior(task.log_prior, np.stack(heard))
        except DegeneratePosterior:
            posteriors[agent] = prior
            muted.add(agent)
    return posteriors, frozenset(muted)


def simulate_turn(
    backend: LMBackend,
    receiver: Receiver,
    task: Task,
    speaker: int,
    utterances: Sequence[Utterance],
    rollouts: int,
    max_tokens: int,
    seed_key: tuple,
    cache: RolloutCache,
    budget: int | None = None,
) -> tuple[list[Generation], list[np.ndarray]]:
    """Draw what the speaker might say next and score each draw.

    Args:
        backend: the generation backend
        receiver: the observation model the listeners read with
        task: the instance
        speaker: the agent that would speak
        utterances: the dialogue so far
        rollouts: number of simulated messages
        max_tokens: per-message cap
        seed_key: run-level key mixed into each rollout's seed; it must not carry the
            round, since the cache is keyed on the turn and a turn can first be reached
            at different rounds under different lambda
        cache: store shared across lambda values and receivers
        budget: word cap instructed in the prompt

    Returns:
        The simulated messages and their (|H|,) log likelihoods under `receiver`
    """
    history = tuple(transcript_lines(utterances))
    generation_key = (speaker, history)
    if generation_key not in cache.generations:
        prefix = sender_prefix_ids(
            backend.tokenizer(),
            task,
            task.hypothesis_text(task.briefings[speaker]),
            list(history),
            budget=budget,
        )
        seeds = [derive_seed(*seed_key, speaker, history, r) for r in range(rollouts)]
        cache.generations[generation_key] = backend.generate(
            [prefix] * rollouts, max_tokens=max_tokens, seeds=seeds
        )
    drawn = cache.generations[generation_key]
    if len(drawn) < rollouts:
        raise ValueError(
            f"cache holds {len(drawn)} rollouts for this turn but {rollouts} were asked "
            "for; clear the cache rather than mixing rollout counts in one sweep"
        )

    # score the whole cached turn, never the slice, or a later call asking for more
    # rollouts gets more draws than scores
    score_key = (receiver.name, speaker, history)
    if score_key not in cache.scores:
        cache.scores[score_key] = list(
            receiver.log_likelihoods(task, drawn, list(history))
        )
    return drawn[:rollouts], cache.scores[score_key][:rollouts]


def speak_or_stop(
    task: Task,
    speaker: int,
    scored: dict[int, list[np.ndarray]],
    candidate_scores: Sequence[np.ndarray],
    candidate_tokens: Sequence[int],
    lam: float,
    round_index: int,
) -> Decision:
    """Myopic value of information: speak when the expected gain beats the token price.

    The value of speaking is the expected rise in `team_confidence` once the message is
    folded into the listeners' beliefs, estimated by averaging over the simulated draws.
    This is the standard one-step rule, and it is known to overcommunicate: each agent
    evaluates its own message in isolation, so none of them credits a teammate with saying
    the same thing a turn later

    A simulation whose message contradicts everything the speaker could hold is worth
    exactly what it says: the listeners discard it, so the value of that branch is the
    value of having stayed silent, and any earlier message of the speaker's is discarded
    with it

    The realized turn is the first simulation, so with a single rollout the rule prices
    exactly the message it is about to send and stops being an expectation. Two or more
    keeps it one

    Args:
        task: the instance
        speaker: the agent choosing
        scored: log likelihoods already heard, per agent
        candidate_scores: (|H|,) log likelihoods of each simulated message
        candidate_tokens: length of each simulated message
        lam: token price, in units of probability per token
        round_index: which round this is

    Returns:
        The choice and the quantities behind it

    Raises:
        ValueError: if no candidate was supplied
    """
    if not len(candidate_scores):
        raise ValueError("value of information needs at least one simulated message")
    posteriors, _ = _posteriors(task, scored)
    before = team_confidence(task, posteriors)

    after, collapsed = [], 0
    for candidate in candidate_scores:
        extended = {agent: list(heard) for agent, heard in scored.items()}
        extended.setdefault(speaker, []).append(candidate)
        posteriors, muted = _posteriors(task, extended)
        after.append(team_confidence(task, posteriors))
        collapsed += speaker in muted

    voi = float(np.mean(after)) - before
    expected_tokens = float(np.mean(candidate_tokens))
    price = lam * expected_tokens
    return Decision(
        round_index=round_index,
        speaker=speaker,
        speak=bool(voi > price),
        voi=voi,
        expected_tokens=expected_tokens,
        price=price,
        collapsed_rollouts=collapsed,
        confidence=before,
    )


def conditional_voi(
    backend: LMBackend,
    receiver: Receiver,
    task: Task,
    speaker: int,
    utterances: Sequence[Utterance],
    scored: dict[int, list[np.ndarray]],
    candidates: Sequence[Generation],
    candidate_scores: Sequence[np.ndarray],
    rollouts: int,
    max_tokens: int,
    seed_key: tuple,
    cache: RolloutCache,
    budget: int | None = None,
) -> tuple[float, int]:
    """What the message adds once the rest of the round has spoken too.

    A hidden profile is superadditive: no single briefing moves the decision, so a
    one-step rule prices every opening message at nothing and the team never starts. This
    values the message against the same round completed without it, which is the marginal
    contribution rather than the solo effect, and is large exactly when the agent is
    needed

    Only the agents after this one in the round are simulated, so the last speaker in a
    round is priced myopically; by then there is nothing left to wait for

    Args:
        backend: the generation backend
        receiver: the observation model
        task: the instance
        speaker: the agent choosing
        utterances: the dialogue so far
        scored: log likelihoods already heard, per agent
        candidates: the speaker's own simulated messages
        candidate_scores: their log likelihoods
        rollouts: simulations per turn
        max_tokens: per-message cap
        seed_key: run-level key for the continuation draws
        cache: store shared across lambda values and receivers
        budget: word cap instructed in the prompt

    Returns:
        The marginal value of speaking and how many branches muted an agent
    """
    rest = list(range(speaker + 1, task.num_agents))

    def complete(start_utterances, start_scored):
        """Let the remaining agents speak once each, then value the result."""
        said, heard = list(start_utterances), {
            a: list(v) for a, v in start_scored.items()
        }
        # one draw per continuing agent: the first step is averaged over rollouts, the
        # tail is a single sample, which is where the cost is kept down
        for agent in rest:
            # full width so the cache stays uniform, and so the main loop reuses
            # these draws if it reaches the same turn
            drawn, scores = simulate_turn(
                backend,
                receiver,
                task,
                agent,
                said,
                rollouts,
                max_tokens,
                seed_key,
                cache,
                budget=budget,
            )
            said.append(Utterance(speaker=agent, generation=drawn[0]))
            heard.setdefault(agent, []).append(scores[0])
        posteriors, muted = _posteriors(task, heard)
        return team_confidence(task, posteriors), bool(muted)

    without, collapsed = complete(utterances, scored)
    values = []
    for message, score in zip(candidates, candidate_scores):
        said = list(utterances) + [Utterance(speaker=speaker, generation=message)]
        heard = {agent: list(v) for agent, v in scored.items()}
        heard.setdefault(speaker, []).append(score)
        value, broke = complete(said, heard)
        values.append(value)
        collapsed += broke
    return float(np.mean(values)) - without, collapsed


@dataclass(frozen=True)
class StoppingRun:
    """What one dialogue under one token price produced.

    Attributes:
        utterances: the messages actually spoken, in turn order
        decisions: every SPEAK or STOP choice, including the ones that stopped
        tokens: total tokens spoken
        rounds_used: rounds that contained at least one message
        muted: agents whose messages were jointly impossible and so were discarded
        posteriors: the listeners' final beliefs
        confidence: team confidence once the dialogue has ended
    """

    utterances: list[Utterance]
    decisions: list[Decision]
    tokens: int
    rounds_used: int
    muted: int
    posteriors: dict[int, np.ndarray]
    confidence: float


def run_stopping_dialogue(
    backend: LMBackend,
    receiver: Receiver,
    task: Task,
    task_index: int,
    lam: float,
    rounds: int,
    max_tokens: int,
    rollouts: int,
    cache: RolloutCache,
    run_seed: int = 0,
    budget: int | None = None,
    lookahead: int = 1,
) -> StoppingRun:
    """Run the dialogue with every agent free to stop, under one token price.

    Each agent in turn simulates its next message, prices it, and speaks only if the
    expected gain clears lam times its length. The message it speaks is the first
    simulation, so the realized turn is a genuine draw from the sender. A round in which
    nobody speaks ends the dialogue

    Silence is uninformative here: an agent that stops leaves every belief untouched. A
    listener could in principle read something into the silence, and this does not

    A 0/-inf observation model can rule every hypothesis out. The speaker that did so is
    muted rather than fatal: its messages are discarded, its teammates keep theirs, and
    the dialogue runs on. Nothing it says later can revive it, so a rule that prices
    messages at what they are worth will not let it speak again

    Args:
        backend: the generation backend
        receiver: the observation model the listeners read with
        task: the instance
        task_index: identifies the task, mixed into the seeds
        lam: token price, in units of probability per token
        rounds: maximum number of rounds T
        max_tokens: per-message cap
        rollouts: simulated messages per decision
        cache: store shared across lambda values and receivers
        run_seed: run-level seed
        budget: word cap instructed in the prompt
        lookahead: 1 prices a message on its own, 2 prices it against the same round
            completed without it

    Returns:
        The transcript, every decision, and the resulting beliefs

    Raises:
        ValueError: on a lookahead other than 1 or 2
    """
    if lookahead not in (1, 2):
        raise ValueError(f"lookahead must be 1 or 2, got {lookahead}")
    utterances: list[Utterance] = []
    decisions: list[Decision] = []
    scored: dict[int, list[np.ndarray]] = {}
    tokens = 0
    rounds_used = 0

    for round_index in range(rounds):
        spoke_this_round = False
        for speaker in range(task.num_agents):
            drawn, candidate_scores = simulate_turn(
                backend,
                receiver,
                task,
                speaker,
                utterances,
                rollouts,
                max_tokens,
                ("stopping", run_seed, task_index),
                cache,
                budget=budget,
            )
            decision = speak_or_stop(
                task,
                speaker,
                scored,
                candidate_scores,
                [generation.tokens for generation in drawn],
                lam,
                round_index,
            )
            if lookahead == 2:
                voi, collapsed_branches = conditional_voi(
                    backend,
                    receiver,
                    task,
                    speaker,
                    utterances,
                    scored,
                    drawn,
                    candidate_scores,
                    rollouts,
                    max_tokens,
                    ("stopping", run_seed, task_index),
                    cache,
                    budget=budget,
                )
                decision = replace(
                    decision,
                    speak=bool(voi > decision.price),
                    voi=voi,
                    collapsed_rollouts=collapsed_branches,
                    myopic_voi=decision.voi,
                )
            decisions.append(decision)
            if not decision.speak:
                continue
            spoke_this_round = True
            utterances.append(Utterance(speaker=speaker, generation=drawn[0]))
            scored.setdefault(speaker, []).append(candidate_scores[0])
            tokens += drawn[0].tokens
        if spoke_this_round:
            rounds_used += 1
        else:
            break

    posteriors, muted = _posteriors(task, scored)
    return StoppingRun(
        utterances=utterances,
        decisions=decisions,
        tokens=tokens,
        rounds_used=rounds_used,
        muted=len(muted),
        posteriors=posteriors,
        confidence=team_confidence(task, posteriors),
    )
