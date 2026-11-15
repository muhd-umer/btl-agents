from __future__ import annotations

from collections.abc import Sequence

from btl.env.tasks import PREAMBLE
from btl.types import Task

SENDER_INSTRUCTION = "Write one short message to the rest of the panel. Reply with the message itself and nothing else."


def bullets(lines: Sequence[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def context_block(task: Task) -> str:
    """The shared context c: the decision, the finalists, and the panel packet F_0.

    Args:
        task: the instance

    Returns:
        Text every agent sees identically
    """
    return "\n".join(
        [
            PREAMBLE,
            "",
            "Finalists:",
            bullets(task.options),
            "",
            "Panel packet, seen by everyone:",
            bullets([task.fact_text(f) for f in task.shared]),
        ]
    )


def transcript_block(lines: Sequence[str]) -> str:
    return "Discussion so far:\n" + "\n".join(lines)


def sender_prefix_ids(
    tokenizer,
    task: Task,
    briefing_text: Sequence[str],
    transcript: Sequence[str] = (),
) -> list[int]:
    """Token ids of the prompt a sender holding `briefing_text` conditions on.

    The briefing comes last because it is the only part that varies across hypotheses during
    scoring; putting the context and transcript first keeps the shared prefix byte-identical
    so vllm's prefix cache survives the swap

    Args:
        tokenizer: the model tokenizer
        task: the instance
        briefing_text: the panellist's own notes h_i, one per line
        transcript: prior messages w_t, already rendered one per line

    Returns:
        Token ids ending at the start of the assistant turn
    """
    parts = [context_block(task)]
    if transcript:
        parts.append(transcript_block(transcript))
    parts += [
        "Your own notes, which no one else has seen:\n" + bullets(briefing_text),
        SENDER_INSTRUCTION,
    ]
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": "\n\n".join(parts)}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
