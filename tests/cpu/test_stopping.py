from __future__ import annotations

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.inference.posterior import agent_posterior
from btl.inference.stopping import (
    Decision,
    RolloutCache,
    run_stopping_dialogue,
    speak_or_stop,
    team_confidence,
)
from btl.reporting import verdict
from btl.types import Generation, Utterance


def task_of(seed: int = 0):
    return generate_task(np.random.default_rng(seed))


def sharp(task, hypothesis: int, strength: float = 8.0) -> np.ndarray:
    """A log-likelihood vector that points hard at one briefing."""
    scores = np.full(len(task.hypotheses), -strength, dtype=float)
    scores[hypothesis] = 0.0
    return scores


def test_team_confidence_is_the_reward_the_team_expects_without_seeing_the_truth():
    """Under the 0/1 reward a listener's expected utility is the mass on the option it
    picks, so the value function the rule maximises is E[1(o_hat = o*)] under its own
    belief. It must never consult task.best_option."""
    task = task_of(0)
    flat = {agent: np.exp(task.log_prior) for agent in range(task.num_agents)}
    uninformed = team_confidence(task, flat)
    assert 1.0 / task.num_options <= uninformed <= 1.0

    # telling every listener exactly what its teammates hold can only sharpen the choice
    certain = {
        agent: np.eye(len(task.hypotheses))[task.briefings[agent]]
        for agent in range(task.num_agents)
    }
    assert team_confidence(task, certain) == pytest.approx(1.0)
    assert team_confidence(task, certain) > uninformed


def test_speak_or_stop_prices_the_message_against_its_length():
    """The whole rule is one comparison: expected gain against lam times tokens. The price
    scales with length, so the same message stops being worth saying as talk gets dear.
    """
    task = task_of(1)
    # the third turn, once two briefings are out, is where one message reliably decides
    heard = {speaker: [sharp(task, task.briefings[speaker])] for speaker in (0, 1)}
    last = [sharp(task, task.briefings[2])]

    free = speak_or_stop(task, 2, heard, last, [60], lam=0.0, round_index=0)
    assert free.voi > 0.0
    assert free.speak
    assert free.price == 0.0

    costly = speak_or_stop(task, 2, heard, last, [60], lam=1.0, round_index=0)
    assert not costly.speak
    assert costly.voi == pytest.approx(free.voi)
    assert costly.price == pytest.approx(60.0)

    breakeven = free.voi / 60.0
    assert speak_or_stop(task, 2, heard, last, [60], breakeven * 0.9, 0).speak
    assert not speak_or_stop(task, 2, heard, last, [60], breakeven * 1.1, 0).speak


def test_the_first_message_looks_cheapest_to_a_one_step_rule():
    """In a hidden profile no single briefing decides the task, so a myopic rule values the
    opening message least and the closing one most. This is the known weakness of one-step
    communication rules, and it is why the sweep reports how often the rule declines to
    speak for free."""
    opening, closing = [], []
    for seed in range(24):
        task = task_of(seed)
        heard: dict[int, list[np.ndarray]] = {}
        for speaker in range(task.num_agents):
            message = sharp(task, task.briefings[speaker])
            decision = speak_or_stop(task, speaker, heard, [message], [50], 0.0, 0)
            (opening if speaker == 0 else closing).append(decision.voi)
            heard.setdefault(speaker, []).append(message)

    assert np.mean(opening) < np.mean(closing)
    # it is still worth speaking on average, which is what keeps the sweep non-degenerate
    assert np.mean(opening + closing) > 0.0


def test_a_message_that_says_nothing_is_not_worth_its_tokens():
    """A draw that leaves every belief where it was has zero value, so at any positive
    price the agent stays quiet."""
    task = task_of(2)
    uninformative = [np.zeros(len(task.hypotheses))]

    decision = speak_or_stop(task, 0, {}, uninformative, [40], lam=1e-9, round_index=0)
    assert decision.voi == pytest.approx(0.0, abs=1e-12)
    assert not decision.speak


def test_value_of_information_falls_once_the_fact_is_already_in_the_transcript():
    """What is worth saying depends on what has been said. Saying it twice is worth less
    than saying it once, which is the redundancy pressure that only appears once T > 1.

    It is not worth exactly nothing: the belief is a product over turns, so a repeat is
    counted as fresh evidence. That is a property of the model, not of the rule.
    """
    task = task_of(3)
    message = sharp(task, task.briefings[0])

    first = speak_or_stop(task, 0, {}, [message], [50], lam=0.0, round_index=0)
    again = speak_or_stop(task, 0, {0: [message]}, [message], [50], 0.0, round_index=1)

    assert first.voi > 0.0
    assert again.voi < first.voi


def test_a_message_that_rules_everything_out_is_worth_nothing_not_a_coin_flip():
    """A 0/1 observation model can rule every hypothesis out. The listeners discard that
    speaker and keep the prior for it, so the branch is worth exactly what silence is.
    Scoring it at 1/K instead would pay it above the no-communication decision, which on
    a hidden profile is reliably wrong."""
    task = task_of(4)
    impossible = np.full(len(task.hypotheses), -np.inf)

    decision = speak_or_stop(task, 0, {}, [impossible], [50], lam=0.0, round_index=0)
    assert decision.collapsed_rollouts == 1
    assert decision.voi == 0.0
    assert not decision.speak

    with pytest.raises(ValueError, match="at least one simulated message"):
        speak_or_stop(task, 0, {}, [], [], lam=0.0, round_index=0)


def test_contradicting_yourself_throws_away_what_you_already_said():
    """Beliefs are a product over the speaker's messages, so one impossible message
    discards the useful ones with it: the listeners are left exactly where they were
    before that speaker opened its mouth."""
    task = task_of(4)
    prior = np.exp(task.log_prior)
    useful = sharp(task, task.briefings[0])
    impossible = np.full(len(task.hypotheses), -np.inf)

    decision = speak_or_stop(
        task, 0, {0: [useful]}, [impossible], [50], lam=0.0, round_index=1
    )
    informed = {agent: prior for agent in range(task.num_agents)}
    informed[0] = agent_posterior(task.log_prior, np.stack([useful]))
    silent = team_confidence(task, {a: prior for a in range(task.num_agents)})

    assert decision.collapsed_rollouts == 1
    assert decision.voi == pytest.approx(silent - team_confidence(task, informed))
    assert decision.voi != 0.0


def briefing_prefix(tokenizer, task, hypothesis_text, transcript, budget=None):
    """Stand-in prompt builder that carries which briefing the speaker holds."""
    return [
        h
        for h in range(len(task.hypotheses))
        if task.hypothesis_text(h) == hypothesis_text
    ]


class _Backend:
    """Sender that echoes its prompt, so a message names the briefing behind it."""

    def __init__(self):
        self.calls = 0

    def tokenizer(self):
        return None

    def generate(self, prompts, max_tokens, seeds, temperature=1.0):
        self.calls += len(prompts)
        return [
            Generation(
                token_ids=tuple(range(10)),
                text=str(prompt[0]),
                finish_reason="stop",
                cumulative_logprob=-1.0,
            )
            for prompt in prompts
        ]


class _Receiver:
    """Reads a message as exact evidence for the briefing that produced it."""

    name = "fake"

    def log_likelihoods(self, task, messages, transcript):
        return np.stack([sharp(task, int(m.text)) for m in messages])


def test_the_dialogue_stops_when_no_agent_will_pay(monkeypatch):
    """A round in which everyone stops ends the dialogue, and a prohibitive price means
    that is the first round: no message, no tokens, beliefs untouched."""
    import btl.inference.stopping as stopping

    task = task_of(5)
    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    backend, receiver = _Backend(), _Receiver()

    silent = run_stopping_dialogue(
        backend,
        receiver,
        task,
        task_index=0,
        lam=10.0,
        rounds=3,
        max_tokens=16,
        rollouts=2,
        cache=RolloutCache(),
    )
    assert silent.utterances == []
    assert silent.tokens == 0
    assert silent.rounds_used == 0
    assert len(silent.decisions) == task.num_agents  # one round, then it gave up
    assert all(not d.speak for d in silent.decisions)
    for agent in range(task.num_agents):
        np.testing.assert_allclose(silent.posteriors[agent], np.exp(task.log_prior))


def test_free_talk_fills_the_rounds_and_a_price_shortens_them(monkeypatch):
    """Accuracy against tokens is the output of the sweep, so the rule has to actually
    respond to lam: free talk should spend more tokens than priced talk."""
    import btl.inference.stopping as stopping

    task = task_of(0)
    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    cache = RolloutCache()

    free = run_stopping_dialogue(
        backend := _Backend(),
        _Receiver(),
        task,
        task_index=0,
        lam=0.0,
        rounds=2,
        max_tokens=16,
        rollouts=2,
        cache=cache,
    )
    assert free.tokens > 0
    assert free.rounds_used >= 1

    # repeating a lambda is a pure cache hit: the turns it visits are already drawn
    spent = backend.calls
    again = run_stopping_dialogue(
        backend,
        _Receiver(),
        task,
        task_index=0,
        lam=0.0,
        rounds=2,
        max_tokens=16,
        rollouts=2,
        cache=cache,
    )
    assert backend.calls == spent
    assert again.tokens == free.tokens

    # a different lambda reaches turns the first sweep never saw, so it draws some more,
    # but it still reuses everything beneath the shared prefix
    priced = run_stopping_dialogue(
        backend,
        _Receiver(),
        task,
        task_index=0,
        lam=10.0,
        rounds=2,
        max_tokens=16,
        rollouts=2,
        cache=cache,
    )
    assert priced.tokens < free.tokens
    assert spent < backend.calls < 2 * spent


def test_the_cache_refuses_to_mix_rollout_counts(monkeypatch):
    """Two sweeps at different rollout counts would silently compare different estimators,
    so a cache written at one count will not serve a larger one."""
    import btl.inference.stopping as stopping

    task = task_of(7)
    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    cache = RolloutCache()
    run_stopping_dialogue(
        _Backend(),
        _Receiver(),
        task,
        task_index=0,
        lam=0.0,
        rounds=1,
        max_tokens=16,
        rollouts=2,
        cache=cache,
    )
    with pytest.raises(ValueError, match="clear the cache"):
        run_stopping_dialogue(
            _Backend(),
            _Receiver(),
            task,
            task_index=0,
            lam=0.0,
            rounds=1,
            max_tokens=16,
            rollouts=4,
            cache=cache,
        )


def test_a_decision_records_the_level_its_value_was_measured_from():
    """voi is a difference, so on its own it fixes the shape of the confidence path and
    not its height. Recording the level the turn was priced from is what lets the path a
    dialogue walks be read back exactly, rather than reconstructed by accumulating
    expected changes onto a known start."""
    task = task_of(5)
    heard = {0: [sharp(task, task.briefings[0])]}
    message = [sharp(task, task.briefings[1])]

    decision = speak_or_stop(task, 1, heard, message, [50], lam=0.0, round_index=0)

    prior = np.exp(task.log_prior)
    before = {agent: prior for agent in range(task.num_agents)}
    before[0] = agent_posterior(task.log_prior, np.stack(heard[0]))
    assert decision.confidence == pytest.approx(team_confidence(task, before))

    after = dict(before)
    after[1] = agent_posterior(task.log_prior, np.stack(message))
    assert decision.confidence + decision.voi == pytest.approx(
        team_confidence(task, after)
    )


def test_the_run_carries_the_confidence_it_finished_on(monkeypatch):
    """A dialogue that uses every round never prices the state it ends in, so no Decision
    carries the last point of the path. The run does."""
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    task = task_of(6)
    run = run_stopping_dialogue(
        _Backend(),
        _Receiver(),
        task,
        task_index=0,
        lam=-1.0,
        rounds=2,
        max_tokens=16,
        rollouts=2,
        cache=RolloutCache(),
    )

    assert run.rounds_used == 2
    assert run.confidence == pytest.approx(team_confidence(task, run.posteriors))
    # every turn spoke, so each choice was priced from the state the one before it left
    assert len(run.decisions) == 2 * task.num_agents


def test_decision_records_what_it_was_asked():
    decision = Decision(
        round_index=1,
        speaker=2,
        speak=True,
        voi=0.25,
        expected_tokens=40.0,
        price=0.04,
        collapsed_rollouts=0,
        confidence=0.6,
    )
    assert decision.speak and decision.voi > decision.price


def test_a_myopic_rule_can_deadlock_when_no_single_message_decides(monkeypatch):
    """A hidden profile is built so that no agent alone can identify the best option. A
    one-step rule prices exactly that message, so on some tasks every agent declines to
    open even when talk is free, and the team stays silent. The sweep reports this as
    silent_tasks rather than hiding it."""
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    silent = 0
    for seed in range(12):
        run = run_stopping_dialogue(
            _Backend(),
            _Receiver(),
            task_of(seed),
            task_index=seed,
            lam=0.0,
            rounds=2,
            max_tokens=16,
            rollouts=1,
            cache=RolloutCache(),
        )
        silent += run.tokens == 0
    assert 0 < silent < 12, "deadlock should be real but not universal"


def test_a_negative_price_recovers_always_speak(monkeypatch):
    """Subsidised talk is the reference arm of the same sweep: with lam below any plausible
    loss every agent speaks every round, which is the fixed-dialogue behaviour the rest of
    the project measures."""
    import btl.inference.stopping as stopping

    task = task_of(6)  # a task the rule deadlocks on at lam = 0
    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)

    quiet = run_stopping_dialogue(
        _Backend(),
        _Receiver(),
        task,
        task_index=0,
        lam=0.0,
        rounds=2,
        max_tokens=16,
        rollouts=1,
        cache=RolloutCache(),
    )
    always = run_stopping_dialogue(
        _Backend(),
        _Receiver(),
        task,
        task_index=0,
        lam=-1.0,
        rounds=2,
        max_tokens=16,
        rollouts=1,
        cache=RolloutCache(),
    )
    assert quiet.tokens == 0
    assert len(always.utterances) == 2 * task.num_agents
    assert always.rounds_used == 2


def test_the_sweep_does_not_depend_on_the_order_of_lambda(monkeypatch):
    """A turn is cached on (speaker, history), so its seeds must come from that and not
    from the round it happened to be reached in. Otherwise the same turn drawn first
    under a different lambda gets different messages and the sweep stops being
    reproducible."""
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    task = task_of(0)

    def sweep(order):
        cache, out = RolloutCache(), {}
        for lam in order:
            run = run_stopping_dialogue(
                _Backend(),
                _Receiver(),
                task,
                task_index=0,
                lam=lam,
                rounds=2,
                max_tokens=16,
                rollouts=2,
                cache=cache,
            )
            out[lam] = (run.tokens, len(run.utterances))
        return out

    assert sweep([0.0, 10.0]) == sweep([10.0, 0.0])


def test_the_score_cache_cannot_return_more_draws_than_scores(monkeypatch):
    """Scores are taken over the whole cached turn, not the slice a caller happened to ask
    for first, or a later call wanting more rollouts gets draws it has no scores for."""
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    task, cache = task_of(0), RolloutCache()
    stopping.simulate_turn(_Backend(), _Receiver(), task, 0, [], 4, 16, ("k",), cache)

    small = stopping.simulate_turn(
        _Backend(), _Receiver(), task, 0, [], 2, 16, ("k",), cache
    )
    big = stopping.simulate_turn(
        _Backend(), _Receiver(), task, 0, [], 4, 16, ("k",), cache
    )
    assert len(small[0]) == len(small[1]) == 2
    assert len(big[0]) == len(big[1]) == 4


def test_a_second_step_values_the_message_a_one_step_rule_calls_worthless(monkeypatch):
    """The deadlock is superadditivity: no single briefing moves the decision, so the
    opening message is worth nothing on its own and everything as part of a completed
    round. Pricing it against the round without it is what recovers that."""
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    task = task_of(6)  # a task the one-step rule deadlocks on
    backend, receiver, cache = _Backend(), _Receiver(), RolloutCache()

    drawn, scores = stopping.simulate_turn(
        backend, receiver, task, 0, [], 2, 16, ("k",), cache
    )
    myopic = speak_or_stop(task, 0, {}, scores, [10, 10], lam=0.0, round_index=0)
    conditional, _ = stopping.conditional_voi(
        backend, receiver, task, 0, [], {}, drawn, scores, 2, 16, ("k",), cache
    )

    assert (
        not myopic.speak
    ), "this task is chosen because the one-step rule stalls on it"
    assert conditional > myopic.voi
    assert conditional > 0.0


def test_the_last_speaker_in_a_round_has_nothing_to_look_ahead_to(monkeypatch):
    """There is no one left to wait for, so the deeper rule has to agree with the
    one-step rule exactly rather than inventing a difference."""
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    task = task_of(2)
    last = task.num_agents - 1
    backend, receiver, cache = _Backend(), _Receiver(), RolloutCache()

    drawn, scores = stopping.simulate_turn(
        backend, receiver, task, last, [], 2, 16, ("k",), cache
    )
    myopic = speak_or_stop(task, last, {}, scores, [10, 10], lam=0.0, round_index=0)
    conditional, _ = stopping.conditional_voi(
        backend, receiver, task, last, [], {}, drawn, scores, 2, 16, ("k",), cache
    )
    assert conditional == pytest.approx(myopic.voi)


def test_lookahead_must_be_one_or_two(monkeypatch):
    import btl.inference.stopping as stopping

    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)
    with pytest.raises(ValueError, match="lookahead must be 1 or 2"):
        run_stopping_dialogue(
            _Backend(),
            _Receiver(),
            task_of(0),
            task_index=0,
            lam=0.0,
            rounds=1,
            max_tokens=16,
            rollouts=1,
            cache=RolloutCache(),
            lookahead=3,
        )


def test_a_muted_speaker_does_not_end_the_dialogue(monkeypatch):
    """A receiver that rules every hypothesis out for one speaker silences that speaker,
    not the team: its messages are discarded, its teammates keep theirs, and the round
    runs to the end. Stopping there instead would charge the whole team for one agent's
    incoherence."""
    import btl.inference.stopping as stopping

    task = task_of(6)
    monkeypatch.setattr(stopping, "sender_prefix_ids", briefing_prefix)

    class _Contradicts(_Receiver):
        """Reads agent 0 as impossible and everyone else exactly."""

        def log_likelihoods(self, task, messages, transcript):
            scored = super().log_likelihoods(task, messages, transcript)
            speaker = int(messages[0].text)
            if speaker == task.briefings[0]:
                return np.full_like(scored, -np.inf)
            return scored

    run = run_stopping_dialogue(
        _Backend(),
        _Contradicts(),
        task,
        task_index=0,
        lam=-1.0,
        rounds=2,
        max_tokens=16,
        rollouts=2,
        cache=RolloutCache(),
    )
    assert run.muted == 1
    assert run.rounds_used == 2
    assert len(run.utterances) == 2 * task.num_agents
    np.testing.assert_allclose(run.posteriors[0], np.exp(task.log_prior))
    for agent in range(1, task.num_agents):
        assert not np.allclose(run.posteriors[agent], np.exp(task.log_prior))


def test_matching_always_speak_is_a_tie_not_a_loss():
    assert verdict(0.5, 0.4) == "rule"
    assert verdict(0.5, 0.5) == "tie"
    assert verdict(0.4, 0.5) == "always"


def test_a_subsidised_arm_has_nothing_to_compare():
    assert verdict(None, 0.5) is None
    assert verdict(0.5, None) is None
