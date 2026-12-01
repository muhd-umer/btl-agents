from __future__ import annotations

from collections.abc import Sequence

from btl.types import Task


def bullets(lines: Sequence[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def context_block(task: Task) -> str:
    """The shared context c: the decision, the options, and the public facts F_0.

    Args:
        task: the instance

    Returns:
        Text every agent sees identically
    """
    scene = task.scene
    return "\n".join(
        [
            scene.preamble,
            "",
            scene.options_heading,
            bullets(task.options),
            "",
            scene.shared_heading,
            bullets([task.fact_text(f) for f in task.shared]),
        ]
    )


def transcript_block(lines: Sequence[str]) -> str:
    return "Discussion so far:\n" + "\n".join(lines)


BUDGET_INSTRUCTION = "Use at most {budget} words."


def sender_prefix_ids(
    tokenizer,
    task: Task,
    briefing_text: Sequence[str],
    transcript: Sequence[str] = (),
    budget: int | None = None,
) -> list[int]:
    """Token ids of the prompt a sender holding `briefing_text` conditions on.

    The briefing comes last because it is the only part that varies across hypotheses during
    scoring; putting the context and transcript first keeps the shared prefix byte-identical
    so vllm's prefix cache survives the swap

    A budget is part of the prompt, not a decoding setting, so every receiver has to render it
    too or it would score the sender's messages under a prompt the sender never saw

    Args:
        tokenizer: the model tokenizer
        task: the instance
        briefing_text: the agent's private briefing h_i, one per line
        transcript: prior messages w_t, already rendered one per line
        budget: word cap to instruct, or None for the uncapped arm

    Returns:
        Token ids ending at the start of the assistant turn
    """
    parts = [context_block(task)]
    if transcript:
        parts.append(transcript_block(transcript))
    instruction = task.scene.sender_instruction
    if budget is not None:
        if budget <= 0:
            raise ValueError(f"budget must be positive, got {budget}")
        instruction = instruction + " " + BUDGET_INSTRUCTION.format(budget=budget)
    parts += [
        task.scene.briefing_heading + "\n" + bullets(briefing_text),
        instruction,
    ]
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": "\n\n".join(parts)}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
