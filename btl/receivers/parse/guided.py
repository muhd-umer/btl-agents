from __future__ import annotations

import json
from collections.abc import Sequence

from btl.lm.backend import LMBackend
from btl.receivers.parse.base import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    private_facts,
    validate,
)
from btl.types import Task

PROMPT = """A {speaker_noun} sent this message to their {group_noun}:

"{message}"

The {options_noun} under discussion are:
{options}

These statements may or may not appear in the message:
{statements}

Report only what the message actually states.
- stated: one true/false per statement above, in order. Answer true only if the message
  asserts that exact statement, including which {option_noun} it is about. A message that
  attaches the right property to the wrong {option_noun} has not stated it. Do not mark a statement the
  message merely implies.
- recommended_option_number: the {option_noun} the message recommends, or 0 if it recommends none
- stance_per_option: one of "for", "against" or "neutral" for each {option_noun}, in the order listed"""

MAX_TOKENS = 512


def schema(task: Task) -> dict:
    return {
        "type": "object",
        "properties": {
            "stated": {
                "type": "array",
                "items": {"type": "boolean"},
                "minItems": len(private_facts(task)),
                "maxItems": len(private_facts(task)),
            },
            "recommended_option_number": {"type": "integer"},
            "stance_per_option": {
                "type": "array",
                "items": {"type": "string", "enum": list(STANCES)},
                "minItems": task.num_options,
                "maxItems": task.num_options,
            },
        },
        "required": ["stated", "recommended_option_number", "stance_per_option"],
        "additionalProperties": False,
    }


class GuidedParser:
    """L(m) by one schema-constrained greedy generation per message.

    The judge parser needs a forward pass per field per message; this needs one generation for
    all fields at once, which is what makes the pragmatic receiver affordable at scale. Whether
    it is accurate enough to use is a question for the labelled set, not for this docstring
    """

    name = "guided"

    def __init__(self, backend: LMBackend, max_tokens: int = MAX_TOKENS) -> None:
        self.backend = backend
        self.max_tokens = max_tokens

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]:
        tokenizer = self.backend.tokenizer()
        pool = private_facts(task)
        options = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(task.options))
        statements = "\n".join(
            f"{i + 1}. {task.fact_text(fact)}" for i, fact in enumerate(pool)
        )

        prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": PROMPT.format(
                            message=message.strip(),
                            options=options,
                            statements=statements,
                            **vars(task.scene.vocabulary),
                        ),
                    }
                ],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            for message in messages
        ]
        outputs = self.backend.generate_structured(
            prompts, max_tokens=self.max_tokens, schema=schema(task)
        )

        parsed = []
        for output in outputs:
            if output.finish_reason == "length":
                raise RuntimeError(
                    f"structured parse hit the {self.max_tokens}-token cap and the json is truncated"
                )
            payload = json.loads(output.text)
            parsed.append(
                validate(
                    Literal(
                        facts=tuple(bool(flag) for flag in payload["stated"]),
                        recommendation=int(payload["recommended_option_number"]) - 1,
                        stances=tuple(
                            STANCES.index(s) for s in payload["stance_per_option"]
                        ),
                    ),
                    task,
                )
            )
        return parsed
