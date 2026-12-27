"""Text generation by the engines ptxc is compared with (D158): Qwen3-0.6B
in bf16, one conversation at a time, reading a prompt and writing tokens
timed apart.

vLLM and TensorRT-LLM each run in an environment of their own, in
`baselines/engines/`, behind `worker.py`; llama.cpp is timed by its own
`llama-bench`. Run inside `nix develop .#generation`."""

import json
import os
import re
import shutil
import statistics
import subprocess
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import gpu, paths, results, timing
from .models import QWEN3

#: The prompts' lengths, and the tokens written after each.
PROMPTS = (128, 512, 2048)
NEW_TOKENS = 256

#: The most tokens a conversation holds, with room for engines' own.
ROOM = max(PROMPTS) + NEW_TOKENS + 16

#: Timed requests of each kind, after the warmup. Each writing request
#: averages `NEW_TOKENS` tokens, so few are needed.
REPEATS = 10
WARMUPS = 2

#: The runs `llama-bench` makes before its timed ones, and again after them:
#: enough that `nvidia-smi` answers within them on the shortest prompt.
SPARE_RUNS = 10

#: The engines run by `worker.py`, by name, and their packages.
WORKERS = {"vllm": "vllm", "tensorrt-llm": "tensorrt-llm"}
LLAMA = "llama.cpp"
ENGINES = (*WORKERS, LLAMA)

ENVIRONMENTS = paths.ROOT / "baselines" / "engines"

#: Files made for the engines: linker names and llama.cpp's model.
MADE = paths.DATA / "engines"

#: Seconds to read a prompt and write some tokens.
Request = Callable[[list[int], int], float]


def prompt_ids(length: int, seed: int) -> list[int]:
    """`length` token ids of Qwen3's vocabulary, other for each `seed`."""
    return [1000 + (position * 7919 + seed * 104_729) % 100_000 for position in range(length)]


def token_times(reading: list[float], writing: list[float], new: int) -> list[float]:
    """Each token's time in `writing`, seconds of requests for `new` tokens
    past the first, less the median of `reading`, those for the first alone."""
    first = statistics.median(reading)
    return [(seconds - first) / new for seconds in writing]


def series(seconds: list[float]) -> timing.Series:
    return timing.Series([second * 1e6 for second in seconds], 1)


def cases(length: int, clocks: tuple, reading: list[float], tokens: list[float]) -> list[dict]:
    """The two results of a prompt of `length`: reading it, and a token."""
    params = {"model": "qwen3-0.6b", "dtype": "bf16", "prompt": length, "new": NEW_TOKENS}
    name = f"generation/qwen3-0.6b/bf16/p{length}"
    return [
        results.case(f"{name}/prompt", params, clocks, series(reading)),
        results.case(f"{name}/token", params, clocks, series(tokens)),
    ]


def time_requests(request: Request) -> list[dict]:
    timed = []
    for length in PROMPTS:
        for warmup in range(WARMUPS):
            request(prompt_ids(length, REPEATS + warmup), 1 + NEW_TOKENS)
            request(prompt_ids(length, REPEATS + warmup), 1)
        before = gpu.state()
        reading = [request(prompt_ids(length, seed), 1) for seed in range(REPEATS)]
        writing = [request(prompt_ids(length, seed), 1 + NEW_TOKENS) for seed in range(REPEATS)]
        clocks = (before, gpu.state())
        timed += cases(length, clocks, reading, token_times(reading, writing, NEW_TOKENS))
    return timed


def prepended(variable: str, *directories: Path | str) -> str:
    """`directories` ahead of what the environment `variable` holds."""
    held = os.environ.get(variable, "")
    return os.pathsep.join([*map(str, directories), *([held] if held else [])])


def linker_names(libraries: Path, into: Path) -> None:
    """Links each versioned library as the `lib<name>.so` a linker seeks,
    which NVIDIA's runtime packages leave out."""
    shutil.rmtree(into, ignore_errors=True)
    into.mkdir(parents=True)
    for library in sorted(libraries.glob("*.so.*")):
        link = into / f"{library.name.split('.so')[0]}.so"
        if not link.exists():
            link.symlink_to(library)


def environment(venv: Path, links: Path) -> dict[str, str]:
    """The variables an engine finds CUDA and its compilers by: vLLM compiles
    kernels with nvcc at first use, against the CUDA its packages ship."""
    cuda = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
    linker_names(cuda / "lib", links)
    return os.environ | {
        "CUDA_HOME": str(cuda),
        "CUDA_LIB_PATH": str(cuda / "lib"),
        "PATH": prepended("PATH", venv / "bin"),
        "LIBRARY_PATH": prepended("LIBRARY_PATH", links, "/run/opengl-driver/lib"),
        "LD_LIBRARY_PATH": prepended("LD_LIBRARY_PATH", cuda / "lib"),
        "TLLM_WORKER_USE_SINGLE_PROCESS": "1",
        # vLLM and TensorRT-LLM otherwise report the machine and the model.
        "DO_NOT_TRACK": "1",
    }


def synced(engine: str) -> Path:
    """`engine`'s environment, installed as its lock file says."""
    project = ENVIRONMENTS / engine
    subprocess.run(["uv", "sync", "--frozen", "--project", str(project)], check=True)
    return project / ".venv"


def pinned_version(engine: str) -> str:
    """The version of `engine` its project pins."""
    project = tomllib.loads((ENVIRONMENTS / engine / "pyproject.toml").read_text())
    prefix = f"{WORKERS[engine]}=="
    return next(
        need.removeprefix(prefix)
        for need in project["project"]["dependencies"]
        if need.startswith(prefix)
    )


@contextmanager
def worker(engine: str, model: Path, log: Path) -> Iterator[Request]:
    """`engine` with `model` loaded, answering requests; its own output goes
    to `log`."""
    venv = synced(engine)
    replies, theirs = os.pipe()
    program = [venv / "bin" / "python", ENVIRONMENTS / "worker.py", engine, model, ROOM, theirs]
    with log.open("w") as output, os.fdopen(replies) as answers:
        process = subprocess.Popen(
            [str(word) for word in program],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
            pass_fds=[theirs],
            env=environment(venv, MADE / engine / "lib"),
        )
        os.close(theirs)

        def reply() -> dict:
            line = answers.readline()
            if not line:
                raise RuntimeError(f"{engine} stopped; its output is in {log}")
            return json.loads(line)

        def request(prompt: list[int], new: int) -> float:
            print(json.dumps({"prompt": prompt, "new": new}), file=process.stdin, flush=True)
            answer = reply()
            if len(answer["tokens"]) != new:
                raise RuntimeError(f"{engine} wrote {len(answer['tokens'])} tokens of {new}")
            return answer["seconds"]

        try:
            reply()
            yield request
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def gguf(model: Path) -> Path:
    """`model` in llama.cpp's format, still in bf16, by its own converter."""
    out = MADE / LLAMA / f"qwen3-0.6b-{QWEN3[1][:12]}-bf16.gguf"
    if not out.is_file():
        source = Path(os.environ["LLAMA_CPP_SOURCE"])
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".partial")
        convert = [
            source / "convert_hf_to_gguf.py",
            model,
            "--outtype",
            "bf16",
            "--outfile",
            partial,
        ]
        search = {"PYTHONPATH": prepended("PYTHONPATH", source / "gguf-py", source)}
        python = synced("vllm") / "bin" / "python"
        command = [str(word) for word in [python, *convert]]
        subprocess.run(command, check=True, env=os.environ | search)
        partial.rename(out)
    return out


@dataclass(frozen=True)
class LlamaRuns:
    """A `llama-bench` test's timed runs: llama.cpp's build, each run's
    seconds, and the GPU's state before the first and after the last."""

    build: str
    seconds: list[float]
    before: gpu.GpuState
    after: gpu.GpuState


def llama_bench(model: Path, *options: str) -> LlamaRuns:
    """`REPEATS` runs of `llama-bench`'s one test for `options`, all layers
    on the GPU. The GPU falls idle as soon as `llama-bench` exits, so its
    state is read during spare runs, before and after those timed."""
    timed = slice(SPARE_RUNS, SPARE_RUNS + REPEATS)
    command = ["llama-bench", "-m", str(model), "-ngl", "99", "-fa", "1", "-o", "json"]
    command += ["-r", str(timed.stop + SPARE_RUNS), "--progress", *options]
    states, log = [], []
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as process:
        for line in process.stderr:
            log.append(line)
            if prompt_run(line) in (1, timed.stop + 1):
                states.append(gpu.state())
        printed = process.stdout.read()
    if process.returncode != 0:
        raise RuntimeError(f"llama-bench failed:\n{''.join(log)}")
    (test,) = json.loads(printed)
    before, after = states
    seconds = [ns / 1e9 for ns in test["samples_ns"][timed]]
    return LlamaRuns(f"{test['build_number']}-{test['build_commit']}", seconds, before, after)


def prompt_run(line: str) -> int | None:
    """The number, from 1, of the run whose prompt `llama-bench` starts to
    read as it prints `line`, if it does."""
    started = re.search(r": prompt run (\d+)/", line)
    return int(started[1]) if started else None


def time_llama(model: Path) -> tuple[str, list[dict]]:
    """llama.cpp's build and its results. `llama-bench` warms up before each
    test and reads random tokens."""
    timed, build = [], ""
    for length in PROMPTS:
        read = llama_bench(model, "-p", str(length), "-n", "0")
        both = llama_bench(model, "-p", "0", "-n", "0", "-pg", f"{length},{NEW_TOKENS}")
        tokens = token_times(read.seconds, both.seconds, NEW_TOKENS)
        timed += cases(length, (read.before, both.after), read.seconds, tokens)
        build = both.build
    return build, timed


def run(out: Path, engines: list[str]) -> None:
    """Times each of `engines`, writing `out/generation-<engine>.json`."""
    from huggingface_hub import snapshot_download

    name, revision = QWEN3
    model = Path(snapshot_download(name, revision=revision))
    out.mkdir(parents=True, exist_ok=True)
    for engine in engines:
        if engine == LLAMA:
            converted = gguf(model)
            gpu.ensure_idle()
            version, timed = time_llama(converted)
        else:
            gpu.ensure_idle()
            version = pinned_version(engine)
            with worker(engine, model, out / f"generation-{engine}.log") as request:
                timed = time_requests(request)
        framework = results.framework(engine, version, paths.ROOT)
        path = out / f"generation-{engine}.json"
        results.write(path, "generation", framework, gpu.identity(), timed)
        for case in timed:
            print(f"{engine:13} {case['id']:40} {case['median_us'] / 1e3:9.3f} ms", flush=True)
