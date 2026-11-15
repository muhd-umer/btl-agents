from __future__ import annotations

import argparse
import importlib.metadata
import logging
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

TRANSFORMERS_FLOOR = (5, 16, 1)
TRANSFORMERS_CEILING = (5, 21, 0)

PROMPT = "In one sentence, what is a hidden profile task?"

console = Console()
log = logging.getLogger("check_deps")


@dataclass
class Args:
    model: str
    max_model_len: int
    gpu_memory_utilization: float
    enforce_eager: bool
    skip_llm: bool


def parse_version(raw: str) -> tuple[int, ...]:
    head = raw.split("+")[0].split("rc")[0].split("dev")[0].strip(".")
    return tuple(int(part) for part in head.split(".") if part.isdigit())


def check_interpreter() -> None:
    major, minor = sys.version_info[:2]
    if not ((3, 12) <= (major, minor) < (3, 15)):
        raise RuntimeError(f"python {major}.{minor} outside required >=3.12,<3.15")
    venv = Path(__file__).resolve().parent.parent / ".venv"
    if Path(sys.prefix) != venv:
        raise RuntimeError(f"running from {sys.prefix}, not the project venv at {venv}")
    log.info("python %s (%s)", platform.python_version(), sys.executable)
    log.info("platform %s", platform.platform())


def check_torch_cuda() -> int:
    import torch

    log.info("torch %s built against cuda %s", torch.__version__, torch.version.cuda)
    if torch.version.cuda is None:
        raise RuntimeError("torch is a cpu-only build; expected a cuda 13 wheel")
    if parse_version(torch.version.cuda)[0] != 13:
        raise RuntimeError(f"torch cuda {torch.version.cuda}, expected 13.x")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 unsupported on this device")

    count = torch.cuda.device_count()
    for index in range(count):
        major, minor = torch.cuda.get_device_capability(index)
        free, total = torch.cuda.mem_get_info(index)
        log.info(
            "cuda:%d %s sm_%d%d %.1f/%.1f GiB free",
            index,
            torch.cuda.get_device_name(index),
            major,
            minor,
            free / 1024**3,
            total / 1024**3,
        )
    return count


def check_kernels(device_count: int) -> None:
    import torch

    for index in range(device_count):
        device = torch.device(f"cuda:{index}")
        a = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
        b = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
        out = (a @ b).float().cpu()
        if not torch.isfinite(out).all():
            raise RuntimeError(
                f"bf16 matmul on cuda:{index} produced non-finite values"
            )
        log.info("cuda:%d bf16 matmul ok (|out| mean %.3f)", index, out.abs().mean())


def check_collectives(device_count: int) -> None:
    import torch

    log.info("nccl %s", ".".join(str(part) for part in torch.cuda.nccl.version()))
    if device_count > 1:
        log.info(
            "%d devices visible; tensor/data parallel paths available", device_count
        )
    else:
        log.info("single device; tensor/data parallel paths untested here")


def check_libraries() -> None:
    names = (
        "vllm",
        "transformers",
        "hydra-core",
        "omegaconf",
        "wandb",
        "polars",
        "matplotlib",
        "scipy",
    )
    for name in names:
        log.info("%s %s", name, importlib.metadata.version(name))

    version = parse_version(importlib.metadata.version("transformers"))
    if not TRANSFORMERS_FLOOR <= version < TRANSFORMERS_CEILING:
        raise RuntimeError(
            f"transformers {version} outside the window vllm requires "
            f"(>={TRANSFORMERS_FLOOR}, <{TRANSFORMERS_CEILING})"
        )


def check_kernel_cache() -> None:
    """Whether flashinfer's precompiled kernels are installed rather than built at startup.

    uv sync removes anything vllm download-kernels installed outside the lock, which silently
    reverts the engine to jit compilation on first load
    """
    import flashinfer_jit_cache

    log.info(
        "flashinfer kernels %s (cubin %s), prebuilt",
        flashinfer_jit_cache.__version__,
        importlib.metadata.version("flashinfer-cubin"),
    )


def check_hydra() -> None:
    import tempfile

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "probe.yaml").write_text("lam: 0.01\nmax_tokens: 50\n")
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=tmp, version_base=None):
            cfg = compose(config_name="probe")
        GlobalHydra.instance().clear()
    if OmegaConf.to_container(cfg) != {"lam": 0.01, "max_tokens": 50}:
        raise RuntimeError(f"hydra composed an unexpected config: {cfg}")
    log.info("hydra compose ok")


def check_wandb() -> None:
    import wandb

    netrc = Path.home() / ".netrc"
    has_key = bool(os.environ.get("WANDB_API_KEY"))
    has_netrc = netrc.exists() and "api.wandb.ai" in netrc.read_text()
    log.info(
        "wandb %s, credentials %s",
        wandb.__version__,
        (
            "present"
            if (has_key or has_netrc)
            else "absent (use WANDB_MODE=offline or wandb login)"
        ),
    )


def build_engine(args: Args):
    from vllm import LLM

    log.info("loading %s (enforce_eager=%s)", args.model, args.enforce_eager)
    return LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        disable_log_stats=True,
        seed=0,
    )


def chat_prompt_ids(tokenizer) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def check_generation(engine) -> None:
    from vllm import SamplingParams, TokensPrompt

    tokenizer = engine.get_tokenizer()
    prompt = TokensPrompt(prompt_token_ids=chat_prompt_ids(tokenizer))
    output = engine.generate(
        [prompt],
        SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, seed=0, max_tokens=64),
        use_tqdm=False,
    )[0].outputs[0]

    if not output.token_ids:
        raise RuntimeError("vllm generated an empty completion")
    log.info(
        "generated %d tokens (finish_reason=%s): %r",
        len(output.token_ids),
        output.finish_reason,
        output.text.strip()[:70],
    )


def check_prompt_logprobs(engine) -> None:
    """Whether vllm returns a teacher-forced logprob for every prompt token.

    The project scores candidate messages rather than generating them, so prompt_logprobs is
    the primitive everything downstream is built on
    """
    from vllm import SamplingParams, TokensPrompt

    tokenizer = engine.get_tokenizer()
    token_ids = chat_prompt_ids(tokenizer)
    output = engine.generate(
        [TokensPrompt(prompt_token_ids=token_ids)],
        SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seed=0,
            max_tokens=1,
            prompt_logprobs=0,
        ),
        use_tqdm=False,
    )[0]

    if output.prompt_logprobs is None:
        raise RuntimeError("vllm returned no prompt_logprobs")
    if output.prompt_token_ids != token_ids:
        raise RuntimeError("vllm did not preserve the supplied prompt_token_ids")

    total = 0.0
    for position in range(1, len(token_ids)):
        entry = output.prompt_logprobs[position]
        token_id = token_ids[position]
        if entry is None or token_id not in entry:
            raise RuntimeError(
                f"missing logprob for prompt token {token_id} at position {position}"
            )
        total += entry[token_id].logprob
    log.info(
        "prompt_logprobs ok: %d tokens scored, sum %.3f nats", len(token_ids) - 1, total
    )


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="verify the btl-agents environment")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="disable enforce_eager to use cuda graphs",
    )
    parser.add_argument(
        "--skip-llm", action="store_true", help="skip the vllm engine load"
    )
    namespace = parser.parse_args()
    return Args(
        model=namespace.model,
        max_model_len=namespace.max_model_len,
        gpu_memory_utilization=namespace.gpu_memory_utilization,
        enforce_eager=not namespace.compile,
        skip_llm=namespace.skip_llm,
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )
    args = parse_args()

    console.rule("[bold]environment")
    check_interpreter()
    device_count = check_torch_cuda()
    check_kernels(device_count)
    check_collectives(device_count)

    console.rule("[bold]libraries")
    check_libraries()
    check_kernel_cache()
    check_hydra()
    check_wandb()

    if args.skip_llm:
        console.rule("[bold green]ok (llm checks skipped)")
        return 0

    console.rule("[bold]vllm")
    engine = build_engine(args)
    check_generation(engine)
    check_prompt_logprobs(engine)

    console.rule("[bold green]all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
