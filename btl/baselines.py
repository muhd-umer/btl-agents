from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from btl.env.dialogue import transcript_lines
from btl.env.prompts import bullets, context_block, transcript_block
from btl.lm.backend import LMBackend
from btl.seeding import derive_seed
from btl.types import Generation, Task, Utterance

DIRECT_TEAM = "direct_llm_team"
FULL_DISCLOSURE = "single_agent_full_disclosure"
BASELINE_NAMES = (DIRECT_TEAM, FULL_DISCLOSURE)
MODES = ("reasoning", "structured")

_EXPLICIT_CHOICE_RE = re.compile(
    r"(?:final\s+choice|final\s+decision|final\s+answer|choice|decision|recommendation)\s*:\s*(.+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BaselineDecision:
    """One direct end-to-end LLM decision without a task.effects Bayes head."""

    task: int
    baseline: str
    listener: int
    decision: int | None
    best_option: int
    generation: Generation

    @property
    def parsed(self) -> bool:
        return self.decision is not None

    @property
    def correct(self) -> bool:
        return self.decision == self.best_option


def pooled_private_fact_indices(task: Task) -> tuple[int, ...]:
    """Unique private fact indices held by at least one agent, in ascending order.

    Matches the boolean union of ``task.shared`` and all ``task.briefings`` used to define
    ``task.best_option`` without leaking unheld facts from ``task.facts`` or duplicating
    facts shared across overlapping briefings.
    """
    shared_set = set(task.shared)
    held: set[int] = set()
    for briefing in task.briefings:
        held.update(task.hypotheses[briefing])
    return tuple(sorted(held - shared_set))


def choice_schema(options: Sequence[str]) -> dict:
    """JSON schema constraining a structured baseline response to one task option."""
    if not options:
        raise ValueError("options must be non-empty")
    return {
        "type": "object",
        "properties": {
            "choice": {
                "type": "string",
                "enum": list(options),
            }
        },
        "required": ["choice"],
        "additionalProperties": False,
    }


def _validate_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown baseline mode {mode!r}; choose from {MODES}")


def _decision_instruction(task: Task, *, lead: str, mode: str) -> str:
    _validate_mode(mode)
    vocab = task.scene.vocabulary
    options_list = ", ".join(task.options)
    if mode == "reasoning":
        return (
            f"{lead} "
            f"Briefly weigh the evidence for the {vocab.options_noun} in 2-4 concise sentences, "
            "then end with a final line in the exact format:\n"
            f"Final choice: <{vocab.option_noun} name>\n"
            f"Choose exactly one name from: {options_list}."
        )
    return (
        f"{lead} "
        f"Choose exactly one name from: {options_list}. "
        'Reply with JSON containing only the "choice" field.'
    )


def _apply_chat(tokenizer, content: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def direct_team_prompt_text(
    task: Task,
    listener: int,
    transcript: Sequence[str] = (),
    *,
    mode: str = "reasoning",
) -> str:
    """Prompt for one agent picking an option directly from context, transcript, and own notes."""
    if listener < 0 or listener >= task.num_agents:
        raise IndexError(
            f"listener {listener} out of range for task with {task.num_agents} agents"
        )
    vocab = task.scene.vocabulary
    parts = [context_block(task)]
    if transcript:
        parts.append(transcript_block(transcript))
    briefing_text = task.hypothesis_text(task.briefings[listener])
    parts.append(task.scene.briefing_heading + "\n" + bullets(briefing_text))
    lead = (
        f"You are Agent {listener + 1}. Based on the shared information, the discussion, "
        f"and your own notes, decide which {vocab.option_noun} is the right {vocab.choice_noun}."
    )
    parts.append(_decision_instruction(task, lead=lead, mode=mode))
    return "\n\n".join(parts)


def full_disclosure_prompt_text(
    task: Task,
    *,
    mode: str = "reasoning",
) -> str:
    """Prompt for a single agent given all pooled facts (the HiddenBench full-disclosure analog)."""
    vocab = task.scene.vocabulary
    parts = [context_block(task)]
    pooled_private = pooled_private_fact_indices(task)
    if pooled_private:
        heading = f"All private notes collected from the {vocab.group_noun}:"
        parts.append(heading + "\n" + bullets([task.fact_text(f) for f in pooled_private]))
    lead = (
        f"You have been given every piece of information known to the {vocab.group_noun}. "
        f"Based on all of these facts together, decide which {vocab.option_noun} is the "
        f"right {vocab.choice_noun}."
    )
    parts.append(_decision_instruction(task, lead=lead, mode=mode))
    return "\n\n".join(parts)


def direct_team_prefix_ids(
    tokenizer,
    task: Task,
    listener: int,
    transcript: Sequence[str] = (),
    *,
    mode: str = "reasoning",
) -> list[int]:
    return _apply_chat(
        tokenizer,
        direct_team_prompt_text(task, listener, transcript, mode=mode),
    )


def full_disclosure_prefix_ids(
    tokenizer,
    task: Task,
    *,
    mode: str = "reasoning",
) -> list[int]:
    return _apply_chat(
        tokenizer,
        full_disclosure_prompt_text(task, mode=mode),
    )


def _match_unique_option(text: str, options: Sequence[str]) -> int | None:
    cleaned = re.sub(r"[*_`\"'<>]+", "", text).strip()
    if not cleaned:
        return None
    lower_cleaned = cleaned.rstrip(".,;:!?").lower()
    for index, option in enumerate(options):
        if lower_cleaned == option.lower():
            return index
    matched = [
        index
        for index, option in enumerate(options)
        if re.search(rf"(?<!\w){re.escape(option)}(?!\w)", cleaned, re.IGNORECASE)
    ]
    if len(matched) == 1:
        return matched[0]
    return None


def parse_structured_choice(text: str, options: Sequence[str]) -> int | None:
    """Extract the chosen option index from a JSON object with a ``choice`` field."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    choice = payload.get("choice")
    if not isinstance(choice, str):
        return None
    for index, option in enumerate(options):
        if choice == option:
            return index
    lower = choice.strip().lower()
    for index, option in enumerate(options):
        if lower == option.lower():
            return index
    return None


def parse_reasoning_choice(text: str, options: Sequence[str]) -> int | None:
    """Extract the chosen option index from a free-text decision response.

    Checks the last explicit ``Final choice:`` (or equivalent) line first, then the last
    non-empty line, and finally an unambiguous single-option mention across the full text.
    Returns ``None`` whenever the choice is missing or ambiguous.
    """
    stripped = text.strip()
    if not stripped:
        return None

    explicit_matches = list(_EXPLICIT_CHOICE_RE.finditer(stripped))
    if explicit_matches:
        candidate = _match_unique_option(explicit_matches[-1].group(1), options)
        if candidate is not None:
            return candidate

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines:
        candidate = _match_unique_option(lines[-1], options)
        if candidate is not None:
            return candidate

    return _match_unique_option(stripped, options)


def parse_choice(
    text: str,
    options: Sequence[str],
    *,
    mode: str = "reasoning",
) -> int | None:
    _validate_mode(mode)
    if mode == "structured":
        return parse_structured_choice(text, options)
    return parse_reasoning_choice(text, options)


def decision_regret(task: Task, option: int) -> float:
    """Score lost relative to the true best option under pooled ground-truth facts."""
    pooled = task.shared_mask()
    for briefing in task.briefings:
        pooled[list(task.hypotheses[briefing])] = True
    scores = task.option_scores(pooled)
    return float(scores[task.best_option] - scores[option])


def majority_vote(choices: Sequence[int | None]) -> int | None:
    """Strict majority (> half of all voters) among parsed choices, or ``None``."""
    total = len(choices)
    if total == 0:
        return None
    counts = Counter(c for c in choices if c is not None)
    if not counts:
        return None
    top_count = max(counts.values())
    leaders = [option for option, count in counts.items() if count == top_count]
    if len(leaders) == 1 and top_count * 2 > total:
        return leaders[0]
    return None


def evaluate_task_baselines(
    backend: LMBackend,
    task: Task,
    utterances: Sequence[Utterance],
    *,
    task_index: int = 0,
    mode: str = "reasoning",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 0,
) -> list[BaselineDecision]:
    """Run both end-to-end LLM decision baselines on one task (``num_agents + 1`` generations)."""
    return evaluate_baselines(
        backend,
        [task],
        [utterances],
        task_indices=[task_index],
        mode=mode,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )


def evaluate_baselines(
    backend: LMBackend,
    tasks: Sequence[Task],
    utterances_per_task: Sequence[Sequence[Utterance]],
    *,
    task_indices: Sequence[int] | None = None,
    mode: str = "reasoning",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 0,
) -> list[BaselineDecision]:
    """Run Direct LLM Team and Single-Agent Full Disclosure across saved tasks.

    Performs exactly ``task.num_agents + 1`` short generations per task (3 + 1 = 4 for the
    default 3-agent setup).
    """
    _validate_mode(mode)
    if len(tasks) != len(utterances_per_task):
        raise ValueError(
            f"{len(tasks)} tasks but {len(utterances_per_task)} utterance lists"
        )
    if task_indices is None:
        resolved_indices = list(range(len(tasks)))
    else:
        if len(task_indices) != len(tasks):
            raise ValueError(
                f"{len(tasks)} tasks but {len(task_indices)} task_indices"
            )
        resolved_indices = list(task_indices)
    if not tasks:
        return []

    tokenizer = backend.tokenizer()

    if mode == "structured":
        results: list[BaselineDecision] = []
        for task_index, task, utterances in zip(
            resolved_indices, tasks, utterances_per_task
        ):
            transcript = transcript_lines(utterances)
            prompts = [
                direct_team_prefix_ids(
                    tokenizer, task, listener, transcript, mode="structured"
                )
                for listener in range(task.num_agents)
            ]
            prompts.append(
                full_disclosure_prefix_ids(tokenizer, task, mode="structured")
            )
            generations = backend.generate_structured(
                prompts,
                max_tokens=max_tokens,
                schema=choice_schema(task.options),
            )
            for listener in range(task.num_agents):
                gen = generations[listener]
                results.append(
                    BaselineDecision(
                        task=task_index,
                        baseline=DIRECT_TEAM,
                        listener=listener,
                        decision=parse_structured_choice(gen.text, task.options),
                        best_option=task.best_option,
                        generation=gen,
                    )
                )
            full_gen = generations[task.num_agents]
            results.append(
                BaselineDecision(
                    task=task_index,
                    baseline=FULL_DISCLOSURE,
                    listener=-1,
                    decision=parse_structured_choice(full_gen.text, task.options),
                    best_option=task.best_option,
                    generation=full_gen,
                )
            )
        return results

    # Reasoning mode: batch all tasks into a single generate() call for throughput.
    prompts: list[list[int]] = []
    seeds: list[int] = []
    specs: list[tuple[int, Task, str, int]] = []
    for task_index, task, utterances in zip(
        resolved_indices, tasks, utterances_per_task
    ):
        transcript = transcript_lines(utterances)
        for listener in range(task.num_agents):
            prompts.append(
                direct_team_prefix_ids(
                    tokenizer, task, listener, transcript, mode="reasoning"
                )
            )
            seeds.append(derive_seed(seed, "baselines", DIRECT_TEAM, task_index, listener))
            specs.append((task_index, task, DIRECT_TEAM, listener))
        prompts.append(full_disclosure_prefix_ids(tokenizer, task, mode="reasoning"))
        seeds.append(derive_seed(seed, "baselines", FULL_DISCLOSURE, task_index, -1))
        specs.append((task_index, task, FULL_DISCLOSURE, -1))

    generations = backend.generate(
        prompts,
        max_tokens=max_tokens,
        seeds=seeds,
        temperature=temperature,
    )
    return [
        BaselineDecision(
            task=task_index,
            baseline=baseline,
            listener=listener,
            decision=parse_reasoning_choice(gen.text, task.options),
            best_option=task.best_option,
            generation=gen,
        )
        for (task_index, task, baseline, listener), gen in zip(specs, generations)
    ]
