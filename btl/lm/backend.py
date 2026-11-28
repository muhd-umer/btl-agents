from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Protocol

from btl.types import Generation


def enable_batch_invariance() -> None:
    """Make vllm's logprobs independent of batch composition.

    Raises:
        RuntimeError: if vllm was already imported without VLLM_BATCH_INVARIANT=1,
            since the flag is read at import time
    """
    if os.environ.get("VLLM_BATCH_INVARIANT") == "1":
        return
    if "vllm" in sys.modules:
        raise RuntimeError(
            "vllm is already imported; enable_batch_invariance must run before the first import"
        )
    os.environ["VLLM_BATCH_INVARIANT"] = "1"


def _normalize_token_ids(
    value: int | list[int] | tuple[int, ...] | None,
) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple)):
        return {int(token_id) for token_id in value}
    return {int(value)}


class LMBackend(Protocol):
    def tokenizer(self): ...

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        max_tokens: int,
        seeds: Sequence[int],
        temperature: float = 1.0,
    ) -> list[Generation]: ...

    def score(
        self, prefixes: Sequence[Sequence[int]], spans: Sequence[Sequence[int]]
    ) -> list[float]: ...

    def generate_structured(
        self, prompts: Sequence[Sequence[int]], max_tokens: int, schema: dict
    ) -> list[Generation]: ...


class VLLMBackend:
    def __init__(
        self,
        model: str,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.6,
        enforce_eager: bool = True,
        batch_invariant: bool = True,
        seed: int = 0,
    ) -> None:
        if batch_invariant:
            enable_batch_invariance()

        from vllm import LLM
        from vllm.config import StructuredOutputsConfig

        self.model = model
        self.batch_invariant = batch_invariant
        self.enforce_eager = enforce_eager
        self._llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            enable_prefix_caching=True,
            disable_log_stats=True,
            seed=seed,
            # whitespace is only suppressible engine-side; left on, the grammar emits runaway
            # indentation and a nested object overruns any sane token budget
            structured_outputs_config=StructuredOutputsConfig(
                backend="xgrammar", disable_any_whitespace=True
            ),
        )
        self._tokenizer = self._llm.get_tokenizer()

    def tokenizer(self):
        return self._tokenizer

    def stop_token_ids(self) -> set[int]:
        """Every token id that ends an assistant turn for this model.

        tokenizer.eos_token_id is only one of them; Qwen3's generation config also stops on
        <|endoftext|>, so checking the tokenizer attribute alone misclassifies a valid stop

        Returns:
            The union of the generation config's eos ids and the tokenizer's

        Raises:
            RuntimeError: if the model declares no stop token at all
        """
        raw = self._llm.llm_engine.model_config.try_get_generation_config().get(
            "eos_token_id"
        )
        ids = _normalize_token_ids(raw) | _normalize_token_ids(
            self._tokenizer.eos_token_id
        )
        if not ids:
            raise RuntimeError(
                "model declares no stop token ids; the end-of-turn invariant cannot be checked"
            )
        return ids

    def _params(self, seed: int, **overrides):
        from vllm import SamplingParams

        params = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": seed}
        params.update(overrides)
        return SamplingParams(**params)

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        max_tokens: int,
        seeds: Sequence[int],
        temperature: float = 1.0,
    ) -> list[Generation]:
        """Sample one continuation per prompt.

        Args:
            prompts: token-id prefixes, each ending at the start of the assistant turn
            max_tokens: hard cap on message length, which is also the per-token cost lever.
                logprobs=0 is requested so vllm reports cumulative_logprob, the sender-side
                log pi(m | prefix) the replay control compares against
            seeds: one seed per prompt; they must vary across repeated draws of the same
                prompt or every information estimate collapses to a single sample
            temperature: sampling temperature; must remain 1.0 for on-policy sender draws

        Returns:
            One Generation per prompt, in order
        """
        if len(seeds) != len(prompts):
            raise ValueError(f"{len(prompts)} prompts but {len(seeds)} seeds")
        if not prompts:
            return []

        from vllm import TokensPrompt

        outputs = self._llm.generate(
            [TokensPrompt(prompt_token_ids=list(prompt)) for prompt in prompts],
            [
                self._params(
                    seed, max_tokens=max_tokens, logprobs=0, temperature=temperature
                )
                for seed in seeds
            ],
            use_tqdm=False,
        )
        generations = []
        for output in outputs:
            completion = output.outputs[0]
            if not completion.token_ids:
                raise RuntimeError("vllm returned an empty completion")
            if completion.cumulative_logprob is None:
                raise RuntimeError(
                    "vllm returned no cumulative_logprob; the replay control cannot be run"
                )
            generations.append(
                Generation(
                    token_ids=tuple(completion.token_ids),
                    text=completion.text,
                    finish_reason=completion.finish_reason,
                    cumulative_logprob=float(completion.cumulative_logprob),
                )
            )
        return generations

    def generate_structured(
        self, prompts: Sequence[Sequence[int]], max_tokens: int, schema: dict
    ) -> list[Generation]:
        """Greedy generation constrained to a json schema.

        Greedy is right here because the caller is a measurement instrument rather than a
        policy: a parse has to be a deterministic function of the message it reads

        Args:
            prompts: token-id prefixes
            max_tokens: cap on the generated json
            schema: json schema the output must satisfy

        Returns:
            One Generation per prompt, in order
        """
        if not prompts:
            return []

        from vllm import SamplingParams, TokensPrompt
        from vllm.sampling_params import StructuredOutputsParams

        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            structured_outputs=StructuredOutputsParams(json=schema),
        )
        outputs = self._llm.generate(
            [TokensPrompt(prompt_token_ids=list(prompt)) for prompt in prompts],
            params,
            use_tqdm=False,
        )
        generations = []
        for output in outputs:
            completion = output.outputs[0]
            if not completion.token_ids:
                raise RuntimeError("vllm returned an empty structured completion")
            generations.append(
                Generation(
                    token_ids=tuple(completion.token_ids),
                    text=completion.text,
                    finish_reason=completion.finish_reason,
                    cumulative_logprob=0.0,
                )
            )
        return generations

    def score(
        self, prefixes: Sequence[Sequence[int]], spans: Sequence[Sequence[int]]
    ) -> list[float]:
        """Teacher-forced log pi(span | prefix), summed over the span tokens.

        Every pair goes into one call so the batch composition is fixed across hypotheses

        Args:
            prefixes: one token-id prefix per pair
            spans: the continuation token ids to score, aligned with prefixes and scored
                verbatim rather than re-tokenized from text

        Returns:
            One summed logprob in nats per pair, in order
        """
        if len(spans) != len(prefixes):
            raise ValueError(f"{len(prefixes)} prefixes but {len(spans)} spans")
        if not prefixes:
            return []

        from vllm import TokensPrompt

        sequences = [list(prefix) + list(span) for prefix, span in zip(prefixes, spans)]
        outputs = self._llm.generate(
            [TokensPrompt(prompt_token_ids=sequence) for sequence in sequences],
            self._params(0, max_tokens=1, prompt_logprobs=0),
            use_tqdm=False,
        )

        scores = []
        for prefix, sequence, output in zip(prefixes, sequences, outputs):
            if output.prompt_logprobs is None:
                raise RuntimeError("vllm returned no prompt_logprobs")
            if output.prompt_token_ids != sequence:
                raise RuntimeError(
                    "vllm did not preserve the supplied prompt_token_ids"
                )
            total = 0.0
            for position in range(len(prefix), len(sequence)):
                entry = output.prompt_logprobs[position]
                token_id = sequence[position]
                if entry is None or token_id not in entry:
                    raise RuntimeError(
                        f"missing logprob for token {token_id} at position {position}"
                    )
                total += entry[token_id].logprob
            scores.append(total)
        return scores
