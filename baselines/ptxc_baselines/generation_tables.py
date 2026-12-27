"""The text generation suite's tables: ptxc against TensorRT-LLM, vLLM and
llama.cpp, one conversation at a time, reading a prompt and writing tokens
apart (D158). The engines run bf16 alone, so ptxc's quantized models have
nothing beside them."""

from collections.abc import Callable
from dataclasses import dataclass

from .tables import (
    NONE,
    PTXC,
    Results,
    Timing,
    fastest,
    mark,
    milliseconds,
    speed,
    spread,
    table,
    times,
    timings_of,
)

#: The engines, by framework name, with the names their columns take.
ENGINES = {"tensorrt-llm": "TensorRT-LLM", "vllm": "vLLM", "llama.cpp": "llama.cpp"}

#: The ids of the two results of a prompt end so: reading it, and a token
#: written after it.
READING, WRITING = "/prompt", "/token"


@dataclass(frozen=True)
class Row:
    """One phase of one prompt: its parameters, ptxc's timing and each
    engine's by framework name."""

    phase: str
    params: dict
    ptxc: Timing
    engines: dict[str, Timing | None]

    def cells(self) -> list[str]:
        """The cells naming the case."""
        return [self.params["model"], self.params["dtype"], f"{self.params['prompt']:,}"]


def rows(loaded: dict[str, Results]) -> list[Row]:
    """Both phases of every prompt ptxc ran, in its file's order."""
    ptxc = loaded[PTXC]
    return [
        Row(phase, ptxc.params[case], timing, timings_of(loaded, case, ENGINES))
        for case, timing in ptxc.timings.items()
        for phase in (READING, WRITING)
        if case.endswith(phase)
    ]


def tokens_a_second(timing: Timing | None) -> str:
    """The rate tokens of `timing`'s median time come at, marked if the GPU
    capped it."""
    return NONE if timing is None else f"{1e6 / timing.median_us:,.1f}{mark(timing)}"


def summary(found: list[Row]) -> str:
    """Each prompt's time to be read, then the rate tokens are written at
    after it, by every framework, with ptxc's speed against the fastest."""
    reading = compared(found, READING, "ms", milliseconds)
    writing = compared(found, WRITING, "tokens/s", tokens_a_second)
    return f"Reading the prompt:\n\n{reading}\n\nWriting after it:\n\n{writing}"


def compared(
    found: list[Row], phase: str, unit: str, measure: Callable[[Timing | None], str]
) -> str:
    """The table of `phase`, each framework's timing as `measure` gives it
    in `unit`."""
    header = ["Model", "Type", "Prompt tokens"]
    header += [f"{name} {unit}" for name in ("ptxc", *ENGINES.values())]
    body = [
        [
            *row.cells(),
            measure(row.ptxc),
            *(measure(timing) for timing in row.engines.values()),
            times(speed(row.ptxc, fastest(row.engines.values()))),
        ]
        for row in found
        if row.phase == phase
    ]
    return table([*header, "vs fastest"], body)


def full(found: list[Row]) -> str:
    """Each prompt's reading and a token's writing, with every framework's
    median and spread."""
    return (
        f"## Reading the prompt\n\n{spreads(found, READING)}\n\n"
        f"## Writing a token after it\n\n{spreads(found, WRITING)}"
    )


def spreads(found: list[Row], phase: str) -> str:
    """The table of `phase`, each framework's median and spread."""
    header = ["Model", "Type", "Prompt tokens"]
    for name in ("ptxc", *ENGINES.values()):
        header += [f"{name} ms", "p10 to p90"]
    body = []
    for row in found:
        if row.phase != phase:
            continue
        cells = row.cells()
        for timing in (row.ptxc, *row.engines.values()):
            cells += [milliseconds(timing), spread(timing)]
        body.append(cells)
    return table(header, body)
