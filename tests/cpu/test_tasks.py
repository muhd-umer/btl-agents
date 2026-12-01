from __future__ import annotations

import math

import numpy as np
import pytest

from btl.env.dialogue import draw_contexts
from btl.types import Draw, Fact, Generation, Observation, Scene, Task, Vocabulary
from btl.env.tasks import (
    argmax_with_margin,
    generate_task,
    hidden_profile_holds,
    uninformed_decision,
)


def tasks(count: int = 20, **kwargs):
    rng = np.random.default_rng(0)
    return [generate_task(rng, **kwargs) for _ in range(count)]


def test_generated_tasks_satisfy_the_hidden_profile_conditions():
    for task in tasks():
        assert hidden_profile_holds(task, task.briefings, margin=1.0)


def test_shared_facts_alone_point_at_the_wrong_option():
    for task in tasks():
        public = argmax_with_margin(task.effects[task.shared_mask()].sum(0), 1.0)
        assert public is not None
        assert public != task.best_option


def test_every_fact_is_a_distinct_observation():
    """No two facts in a pool may be near-paraphrases, which is what invites misattribution."""
    for task in tasks():
        texts = [fact.text for fact in task.facts]
        assert len(set(texts)) == len(texts)


def test_no_agent_can_decide_alone():
    for task in tasks():
        for briefing in task.briefings:
            mask = task.shared_mask()
            mask[list(task.hypotheses[briefing])] = True
            assert (
                argmax_with_margin(task.effects[mask].sum(0), 1.0) != task.best_option
            )


def test_averaging_over_the_prior_never_reaches_the_best_option():
    for task in tasks():
        assert all(choice != task.best_option for choice in uninformed_decision(task))


def test_comparative_observations_move_two_options_at_once():
    seen = False
    for task in tasks():
        for fact in task.facts:
            nonzero = [e for e in fact.effects if e != 0.0]
            assert len(nonzero) <= 2
            seen |= len(nonzero) == 2
    assert seen


def test_pooling_every_briefing_recovers_the_best_option():
    for task in tasks():
        mask = task.shared_mask()
        for briefing in task.briefings:
            mask[list(task.hypotheses[briefing])] = True
        assert argmax_with_margin(task.effects[mask].sum(0), 1.0) == task.best_option


@pytest.mark.parametrize("sizes", [(1, 2), (2, 3), (3,)])
def test_hypothesis_set_is_every_briefing_of_admissible_size(sizes):
    task = tasks(1, briefing_sizes=sizes)[0]
    private = len(task.facts) - len(task.shared)
    assert len(task.hypotheses) == sum(math.comb(private, size) for size in sizes)


def test_hypothesis_masks_match_the_hypothesis_tuples():
    task = tasks(1)[0]
    masks = task.hypothesis_masks()
    for row, hypothesis in enumerate(task.hypotheses):
        assert set(np.flatnonzero(masks[row])) == set(hypothesis)


def test_digest_is_stable_and_distinguishes_instances():
    first, second = tasks(2)
    assert first.digest == first.digest
    assert first.digest != second.digest


def test_digest_changes_when_scene_changes():
    from dataclasses import replace

    base = toy_task()
    different_instruction = replace(
        base,
        scene=replace(base.scene, sender_instruction="Say something else."),
    )
    different_vocab = replace(
        base,
        scene=replace(
            base.scene,
            vocabulary=replace(base.scene.vocabulary, speaker_noun="panelist"),
        ),
    )

    assert base.digest != different_instruction.digest
    assert base.digest != different_vocab.digest
    assert different_instruction.digest != different_vocab.digest


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_options": 99},
        {"num_shared": 10, "num_facts": 10},
    ],
)
def test_impossible_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        generate_task(np.random.default_rng(0), **kwargs)


def test_unsatisfiable_margin_raises():
    with pytest.raises(RuntimeError):
        generate_task(np.random.default_rng(0), margin=1e6, max_attempts=50)


TOY_OBSERVATIONS = (
    Observation("{a} already has the thing we need.", 3.0),
    Observation("{a} cannot start for a year.", -6.0),
    Observation("{a} is cheaper to run than {b}.", 2.0, -2.0),
    Observation("{a} was mentioned favourably in passing.", 1.0),
    Observation("{a} has an outstanding compliance finding.", -6.0),
    Observation("{a} is nearer the depot.", 2.0),
    Observation("{a} came recommended by the previous team.", 1.0),
    Observation("{a} uses a stack nobody here knows.", -3.0),
    Observation("{a} shares an office with us.", 0.0),
    Observation("{a} has a logo we all dislike.", 0.0),
)


TOY = Scene(
    name="toy",
    preamble="Pick one of the three widgets.",
    option_names=("Alpha", "Beta", "Gamma"),
    observations=TOY_OBSERVATIONS,
    options_heading="Widgets:",
    shared_heading="What everyone knows:",
    briefing_heading="What only you know:",
    sender_instruction="Say something.",
    vocabulary=Vocabulary(
        speaker_noun="reviewer",
        group_noun="review group",
        option_noun="widget",
        options_noun="widgets",
        choice_noun="pick",
    ),
)


def toy_task():
    return generate_task(
        np.random.default_rng(0),
        scene=TOY,
        num_options=3,
        num_facts=9,
        num_shared=3,
        briefing_sizes=(2,),
    )


def test_the_generator_works_on_a_scene_it_has_never_seen():
    """Nothing about the shipped scene may be baked into the generator."""
    task = toy_task()
    assert set(task.options) <= {"Alpha", "Beta", "Gamma"}
    assert all(any(name in fact.text for name in task.options) for fact in task.facts)
    assert hidden_profile_holds(task, task.briefings, margin=1.0)
    assert all(choice != task.best_option for choice in uninformed_decision(task))


def test_a_foreign_scene_is_rendered_in_its_own_voice():
    """Rendering must follow the task's scene, not whichever scene the module imported."""
    from btl.env.prompts import context_block

    rendered = context_block(toy_task())
    assert rendered.startswith("Pick one of the three widgets.")
    assert "Widgets:" in rendered and "What everyone knows:" in rendered
    for leaked in ("hiring", "finalist", "panel", "Priya"):
        assert leaked.lower() not in rendered.lower()


def test_scenes_coexist_in_one_process():
    from btl.env.scenes import HIRING

    toy, hiring = toy_task(), generate_task(np.random.default_rng(0))
    assert toy.scene is TOY and hiring.scene is HIRING
    assert toy.digest != hiring.digest


def test_hidden_profile_holds_ignores_task_briefings_for_alternative_briefings():
    """Passing alternative briefings must not consult task.briefings or task.best_option."""
    facts = (
        Fact("Alpha is shared leader.", (2.5, 0.0, 0.0)),
        Fact("Beta clue 1.", (0.0, 2.0, 0.0)),
        Fact("Beta clue 2.", (0.0, 2.0, 0.0)),
        Fact("Gamma clue 1.", (0.0, 0.0, 2.0)),
        Fact("Gamma clue 2.", (0.0, 0.0, 2.0)),
        Fact("Beta decisive clue.", (0.0, 10.0, 0.0)),
    )
    hypotheses = ((1,), (2,), (3,), (4,), (5,))

    # task.briefings = (4, 4) would fail uninformed_decision (always picks Beta = 1),
    # and task.best_option = 2 disagrees with the pooled best option (Beta = 1) of (0, 1).
    task = Task(
        scene=TOY,
        options=("Alpha", "Beta", "Gamma"),
        facts=facts,
        shared=(0,),
        hypotheses=hypotheses,
        briefings=(4, 4),
        best_option=2,
    )
    assert not hidden_profile_holds(task, task.briefings, margin=1.0)
    assert hidden_profile_holds(task, (0, 1), margin=1.0)

    # Alternative briefings whose pooled best option (Gamma = 2) differs from task.best_option (1).
    valid_task = Task(
        scene=TOY,
        options=("Alpha", "Beta", "Gamma"),
        facts=facts,
        shared=(0,),
        hypotheses=hypotheses,
        briefings=(0, 1),
        best_option=1,
    )
    assert hidden_profile_holds(valid_task, (0, 1), margin=1.0)
    assert hidden_profile_holds(valid_task, (2, 3), margin=1.0)

    # When briefings == task.briefings, task.best_option is still enforced.
    mismatched_best = Task(
        scene=TOY,
        options=("Alpha", "Beta", "Gamma"),
        facts=facts,
        shared=(0,),
        hypotheses=hypotheses,
        briefings=(0, 1),
        best_option=2,
    )
    assert not hidden_profile_holds(
        mismatched_best, mismatched_best.briefings, margin=1.0
    )


def test_draw_contexts_preserves_estimator_transcript():
    task = toy_task()
    gen0 = Generation(
        token_ids=(1,), text="first turn", finish_reason="stop", cumulative_logprob=-0.5
    )
    gen1 = Generation(
        token_ids=(2,),
        text="second turn",
        finish_reason="stop",
        cumulative_logprob=-0.5,
    )
    gen_est = Generation(
        token_ids=(3,),
        text="estimator msg",
        finish_reason="stop",
        cumulative_logprob=-0.5,
    )
    draws = [
        Draw(
            task=0,
            kind="dialogue",
            index=1,
            speaker=1,
            hypothesis=task.briefings[1],
            seed=1,
            prompt_hash="h1",
            generation=gen1,
        ),
        Draw(
            task=0,
            kind="estimator",
            index=0,
            speaker=-1,
            hypothesis=0,
            seed=2,
            prompt_hash="h2",
            generation=gen_est,
        ),
        Draw(
            task=0,
            kind="dialogue",
            index=0,
            speaker=0,
            hypothesis=task.briefings[0],
            seed=0,
            prompt_hash="h0",
            generation=gen0,
        ),
    ]

    default_contexts = draw_contexts(task, draws)
    assert [(d.kind, d.index, t) for d, t in default_contexts] == [
        ("dialogue", 0, []),
        ("dialogue", 1, ["Agent 1: first turn"]),
        ("estimator", 0, []),
    ]

    custom_transcript = ("Agent 1: prior context", "Agent 2: follow-up")
    custom_contexts = draw_contexts(task, draws, estimator_transcript=custom_transcript)
    assert [(d.kind, d.index, t) for d, t in custom_contexts] == [
        ("dialogue", 0, []),
        ("dialogue", 1, ["Agent 1: first turn"]),
        ("estimator", 0, ["Agent 1: prior context", "Agent 2: follow-up"]),
    ]
