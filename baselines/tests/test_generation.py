"""The text-generation baselines, without a GPU or an engine."""

import json
import os
import sys

import pytest

from ptxc_baselines import generation, gpu

IDLE = gpu.GpuState(sm_mhz=2295, mem_mhz=8751, temperature_c=45, events=[])
LOADED = gpu.GpuState(sm_mhz=2295, mem_mhz=8751, temperature_c=55, events=[])


def test_prompts_have_their_length_and_differ_by_seed():
    first, second = generation.prompt_ids(512, 0), generation.prompt_ids(512, 1)

    assert len(first) == 512
    assert first != second
    assert all(0 <= token < 151_643 for token in first + second)


def test_a_token_s_time_leaves_out_reading_the_prompt():
    times = generation.token_times([0.1, 0.3, 0.2], [0.2 + 1.0, 0.2 + 2.0], new=100)

    assert times == pytest.approx([0.01, 0.02])


def test_each_prompt_gives_a_reading_case_and_a_token_case(monkeypatch):
    monkeypatch.setattr(gpu, "state", lambda: IDLE)
    asked = []

    def request(prompt, new):
        asked.append((tuple(prompt), new))
        return 0.01 + 0.005 * (new - 1)

    timed = generation.time_requests(request)

    assert [case["id"] for case in timed[:2]] == [
        "generation/qwen3-0.6b/bf16/p128/prompt",
        "generation/qwen3-0.6b/bf16/p128/token",
    ]
    assert [case["params"]["prompt"] for case in timed[::2]] == list(generation.PROMPTS)
    assert timed[0]["median_us"] == pytest.approx(10_000)
    assert timed[1]["median_us"] == pytest.approx(5_000)
    assert len(timed[0]["samples_us"]) == generation.REPEATS
    warmed = {prompt for prompt, _ in asked[: 2 * generation.WARMUPS]}
    assert warmed.isdisjoint(prompt for prompt, _ in asked[2 * generation.WARMUPS :])


def test_linker_names_leave_out_versions(tmp_path):
    libraries, links = tmp_path / "lib", tmp_path / "links"
    libraries.mkdir()
    for name in ("libcudart.so.13", "libcudart.so.13.0.96", "libnvrtc.so.13", "notes.txt"):
        (libraries / name).touch()

    generation.linker_names(libraries, links)

    assert sorted(link.name for link in links.iterdir()) == ["libcudart.so", "libnvrtc.so"]


def test_engines_are_told_not_to_track(tmp_path):
    assert generation.environment(tmp_path / "venv", tmp_path / "links")["DO_NOT_TRACK"] == "1"


def test_versions_are_the_ones_each_project_pins():
    assert generation.pinned_version("vllm") == "0.35.0"
    assert generation.pinned_version("tensorrt-llm") == "1.3.0"


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    """An engine that writes one token fewer than asked past ten."""
    program = tmp_path / "worker.py"
    program.write_text(
        "import json, os, sys\n"
        "with os.fdopen(int(sys.argv[4]), 'w') as replies:\n"
        "    print('loading')\n"
        "    print(json.dumps({'ready': True}), file=replies, flush=True)\n"
        "    for line in sys.stdin:\n"
        "        new = json.loads(line)['new']\n"
        "        if new == 99: sys.exit('crashed')\n"
        "        reply = {'seconds': 0.5, 'tokens': [7] * min(new, 10)}\n"
        "        print(json.dumps(reply), file=replies, flush=True)\n"
    )
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    monkeypatch.setattr(generation, "ENVIRONMENTS", tmp_path)
    monkeypatch.setattr(generation, "MADE", tmp_path / "made")
    monkeypatch.setattr(generation, "synced", lambda engine: tmp_path)
    return tmp_path


def test_a_worker_answers_with_its_time_and_logs_apart(fake_engine):
    log = fake_engine / "log"

    with generation.worker("vllm", fake_engine, log) as request:
        assert request([1, 2], 3) == 0.5

    assert log.read_text() == "loading\n"


def test_a_worker_that_stops_early_or_crashes_is_an_error(fake_engine):
    with generation.worker("vllm", fake_engine, fake_engine / "log") as request:
        with pytest.raises(RuntimeError, match="10 tokens of 11"):
            request([1], 11)
        with pytest.raises(RuntimeError, match="stopped"):
            request([1], 99)


def test_llama_s_results_are_its_reading_and_its_whole_requests(monkeypatch):
    warmer = gpu.GpuState(sm_mhz=2295, mem_mhz=8751, temperature_c=60, events=[])

    def bench(model, *options):
        whole = "-pg" in options
        seconds = 0.02 + (0.005 * generation.NEW_TOKENS if whole else 0)
        states = (IDLE, warmer) if whole else (LOADED, IDLE)
        return generation.LlamaRuns("12977-1579b02", [seconds] * generation.REPEATS, *states)

    monkeypatch.setattr(generation, "llama_bench", bench)

    build, timed = generation.time_llama("model.gguf")

    assert build == "12977-1579b02"
    assert timed[0]["median_us"] == pytest.approx(20_000)
    assert timed[1]["median_us"] == pytest.approx(5_000)
    assert timed[0]["clocks"]["before"] == LOADED.as_json()
    assert timed[0]["clocks"]["after"] == warmer.as_json()
    assert json.dumps(timed)


@pytest.fixture
def fake_llama_bench(tmp_path, monkeypatch):
    """A `llama-bench` whose every run takes as many seconds as its number,
    from 1, and which fails for a model called `broken`."""
    program = tmp_path / "llama-bench"
    program.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "if 'broken' in sys.argv: sys.exit('failed to load model')\n"
        "runs = int(sys.argv[sys.argv.index('-r') + 1])\n"
        "print('llama-bench: benchmark 1/1: warmup prompt run', file=sys.stderr)\n"
        "for run in range(1, runs + 1):\n"
        "    for kind in ('prompt', 'generation'):\n"
        "        print(f'llama-bench: benchmark 1/1: {kind} run {run}/{runs}', file=sys.stderr)\n"
        "samples = [run * 10**9 for run in range(1, runs + 1)]\n"
        "print(json.dumps([{'samples_ns': samples, 'build_number': 7, 'build_commit': 'abc'}]))\n"
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)


def test_llama_bench_s_clocks_are_read_as_it_runs_and_its_middle_runs_kept(
    fake_llama_bench, monkeypatch
):
    states = iter([LOADED, IDLE])
    monkeypatch.setattr(gpu, "state", lambda: next(states))

    runs = generation.llama_bench("model.gguf", "-p", "128")

    first = generation.SPARE_RUNS + 1
    assert runs.seconds == list(range(first, first + generation.REPEATS))
    assert (runs.build, runs.before, runs.after) == ("7-abc", LOADED, IDLE)
    assert next(states, None) is None


def test_a_llama_bench_that_fails_is_an_error_with_what_it_printed(fake_llama_bench):
    with pytest.raises(RuntimeError, match="failed to load model"):
        generation.llama_bench("broken")


def test_only_a_line_that_starts_a_prompt_names_its_run():
    line = "llama-bench: benchmark 1/2: {} run 21/30\n"

    assert generation.prompt_run(line.format("prompt")) == 21
    assert generation.prompt_run(line.format("generation")) is None
    assert generation.prompt_run("llama-bench: benchmark 1/2: warmup prompt run\n") is None
