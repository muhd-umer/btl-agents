from __future__ import annotations

import shlex
import subprocess
from datetime import datetime, timezone

import modal

APP_DIR = "/app"
HF_CACHE_DIR = "/root/.cache/huggingface"
OUTPUTS_DIR = f"{APP_DIR}/outputs"
DEFAULT_GPU = "H100"

app = modal.App("btl-agents")

hf_cache_vol = modal.Volume.from_name("btl-hf-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("btl-outputs", create_if_missing=True)
VOLUMES = {
    HF_CACHE_DIR: hf_cache_vol,
    OUTPUTS_DIR: outputs_vol,
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "WANDB_MODE": "offline",
            "UV_PROJECT_ENVIRONMENT": f"{APP_DIR}/.venv",
        }
    )
    .workdir(APP_DIR)
    .add_local_file("pyproject.toml", f"{APP_DIR}/pyproject.toml", copy=True)
    .add_local_file(".python-version", f"{APP_DIR}/.python-version", copy=True)
    .add_local_file("README.md", f"{APP_DIR}/README.md", copy=True)
    .run_commands("uv sync --dev")
    .add_local_dir("btl", f"{APP_DIR}/btl")
    .add_local_dir("conf", f"{APP_DIR}/conf")
    .add_local_dir("experiments", f"{APP_DIR}/experiments")
    .add_local_dir("scripts", f"{APP_DIR}/scripts")
    .add_local_dir("tests", f"{APP_DIR}/tests")
)

COMMANDS: dict[str, list[str]] = {
    "check-deps": ["uv", "run", "python", "scripts/check_deps.py"],
    "test-cpu": ["uv", "run", "pytest", "tests/cpu"],
    "test-gpu": ["uv", "run", "pytest", "tests/gpu"],
    "test": ["uv", "run", "pytest"],
    "sample": ["uv", "run", "python", "-m", "experiments.sample"],
    "controls": ["uv", "run", "python", "-m", "experiments.controls"],
    "measure": ["uv", "run", "python", "-m", "experiments.measure"],
    "paraphrase": ["uv", "run", "python", "-m", "experiments.paraphrase"],
    "baselines": ["uv", "run", "python", "-m", "experiments.baselines"],
}

EXPERIMENT_COMMANDS = frozenset(
    {"sample", "controls", "measure", "paraphrase", "baselines"}
)
DRAW_CONSUMER_COMMANDS = frozenset(
    {"controls", "measure", "paraphrase", "baselines"}
)
MANAGED_PIPELINE_KEYS = frozenset({"hydra.run.dir", "draws_dir"})


def _override_key(arg: str) -> str | None:
    """Return the Hydra key being assigned in ``arg``, stripping ``+``/``++`` prefixes."""
    if "=" not in arg:
        return None
    return arg.split("=", 1)[0].lstrip("+")


def _reject_managed_overrides(cmd: str, extra: list[str]) -> None:
    bad = [arg for arg in extra if _override_key(arg) in MANAGED_PIPELINE_KEYS]
    if bad:
        joined = ", ".join(bad)
        raise SystemExit(
            f"--args may not override hydra.run.dir or draws_dir for --cmd {cmd} "
            f"(managed per stage via --run-name): {joined}"
        )


def _build_commands(
    cmd: str, extra: list[str], run_name: str = ""
) -> tuple[list[list[str]], str | None]:
    """Build remote command argv lists and return ``(commands, pipeline_run_name)``."""
    if cmd == "pipeline":
        _reject_managed_overrides(cmd, extra)
        name = run_name or datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        draws_dir = f"outputs/{name}/sample"
        commands = [
            [*COMMANDS["sample"], f"hydra.run.dir={draws_dir}", *extra],
            [
                *COMMANDS["controls"],
                f"draws_dir={draws_dir}",
                f"hydra.run.dir=outputs/{name}/controls",
                *extra,
            ],
            [
                *COMMANDS["measure"],
                f"draws_dir={draws_dir}",
                f"hydra.run.dir=outputs/{name}/measure",
                *extra,
            ],
            [
                *COMMANDS["paraphrase"],
                f"draws_dir={draws_dir}",
                f"hydra.run.dir=outputs/{name}/paraphrase",
                *extra,
            ],
        ]
        return commands, name

    if cmd == "resume":
        if not run_name:
            raise SystemExit("--run-name is required for --cmd resume")
        _reject_managed_overrides(cmd, extra)
        draws_dir = f"outputs/{run_name}/sample"
        commands = [
            [
                *COMMANDS["controls"],
                f"draws_dir={draws_dir}",
                f"hydra.run.dir=outputs/{run_name}/controls",
                *extra,
            ],
            [
                *COMMANDS["measure"],
                f"draws_dir={draws_dir}",
                f"hydra.run.dir=outputs/{run_name}/measure",
                *extra,
            ],
            [
                *COMMANDS["paraphrase"],
                f"draws_dir={draws_dir}",
                f"hydra.run.dir=outputs/{run_name}/paraphrase",
                *extra,
            ],
        ]
        return commands, run_name

    if cmd not in COMMANDS:
        valid = ", ".join([*COMMANDS, "pipeline", "resume"])
        raise SystemExit(f"Unknown --cmd {cmd!r}. Choose from: {valid}")

    if cmd not in EXPERIMENT_COMMANDS:
        if run_name:
            valid_exp = ", ".join([*sorted(EXPERIMENT_COMMANDS), "pipeline", "resume"])
            raise SystemExit(
                f"--run-name is not supported for --cmd {cmd!r} "
                f"(use with: {valid_exp})"
            )
        return [[*COMMANDS[cmd], *extra]], None

    defaults: list[str] = []
    if run_name:
        overridden = {key for arg in extra if (key := _override_key(arg)) is not None}
        if cmd in DRAW_CONSUMER_COMMANDS and "draws_dir" not in overridden:
            defaults.append(f"draws_dir=outputs/{run_name}/sample")
        if "hydra.run.dir" not in overridden:
            defaults.append(f"hydra.run.dir=outputs/{run_name}/{cmd}")
    return [[*COMMANDS[cmd], *defaults, *extra]], None


def _run_commands(commands: list[list[str]]) -> None:
    hf_cache_vol.reload()
    outputs_vol.reload()
    try:
        for argv in commands:
            print(f"\n==> {' '.join(argv)}", flush=True)
            subprocess.run(argv, cwd=APP_DIR, check=True)
            hf_cache_vol.commit()
            outputs_vol.commit()
    finally:
        hf_cache_vol.commit()
        outputs_vol.commit()


@app.function(image=image, volumes=VOLUMES, timeout=1800)
def run_cpu(commands: list[list[str]]) -> None:
    _run_commands(commands)


@app.function(image=image, gpu=DEFAULT_GPU, volumes=VOLUMES, timeout=21600)
def run_gpu(commands: list[list[str]]) -> None:
    _run_commands(commands)


@app.local_entrypoint()
def main(
    cmd: str = "check-deps",
    args: str = "",
    gpu: str = DEFAULT_GPU,
    run_name: str = "",
    hf_secret: str = "",
) -> None:
    """Run btl-agents tasks on Modal.

    Examples:
        modal run modal_app.py --cmd check-deps
        modal run modal_app.py --cmd test-cpu
        modal run modal_app.py --cmd test-gpu --gpu L4
        modal run modal_app.py --cmd sample --args "engine.model=Qwen/Qwen3-4B num_tasks=4"
        modal run modal_app.py --cmd pipeline --run-name qwen3-4b-v1 --args "engine.model=Qwen/Qwen3-4B"
        modal run modal_app.py --cmd baselines --run-name qwen3-4b-v1 --args "engine.model=Qwen/Qwen3-4B"
    """
    extra = shlex.split(args) if args else []
    commands, pipeline_name = _build_commands(cmd, extra, run_name=run_name)
    secrets = [modal.Secret.from_name(hf_secret)] if hf_secret else []

    if cmd == "test-cpu":
        run_cpu.with_options(secrets=secrets).remote(commands)
    else:
        run_gpu.with_options(gpu=gpu, secrets=secrets).remote(commands)

    if pipeline_name is not None:
        print(
            f"\nDone! Download results with:\n  mkdir -p outputs && modal volume get btl-outputs {pipeline_name} ./outputs"
        )
