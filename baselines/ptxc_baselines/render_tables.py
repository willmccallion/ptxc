"""`ptxc-baselines render`: the README's result tables from one run's
results, `bench/results/<run>/`, as BENCHMARKING.md describes (D77).

The README gets a summary per suite between its `<!-- bench:<suite>:begin
-->` and `<!-- bench:<suite>:end -->` markers, which links to `<suite>.md`
beside the results, where every case is; and where the run tuned the
models, a table of the tuning against TVM's between the `tuning` markers,
and where it timed builds, a table of them between the `build` markers.
A suite with no ptxc results in the run is left as it was. Results from
uncommitted code, a case that was not verified, and a series whose clocks
moved are refused, but for a baseline's slowed by the power cap (D129)."""

import os
from collections.abc import Callable
from pathlib import Path

from . import (
    build_tables,
    conv_tables,
    gemm_tables,
    generation_tables,
    models_tables,
    tuning_tables,
)
from .tables import RenderError, Results, capped_note, load, replace_between, write_full

__all__ = ["RenderError", "render"]

#: Each suite: its title, and how its summary and full tables are made.
SUITES: dict[str, tuple[str, Callable[[dict[str, Results]], list], Callable, Callable]] = {
    "gemm": ("GEMM against cuBLAS", gemm_tables.rows, gemm_tables.summary, gemm_tables.full),
    "conv": (
        "ResNet-50's convolutions against cuDNN",
        conv_tables.rows,
        conv_tables.summary,
        conv_tables.full,
    ),
    "models": (
        "Whole models against PyTorch, torch.compile, ONNX Runtime and TensorRT",
        models_tables.rows,
        models_tables.summary,
        models_tables.full,
    ),
    "generation": (
        "Text generation against TensorRT-LLM, vLLM and llama.cpp",
        generation_tables.rows,
        generation_tables.summary,
        generation_tables.full,
    ),
}


def render(directory: Path, readme: Path) -> list[str]:
    """Rewrites `readme`'s tables and writes each suite's full tables from
    the results in `directory`; the suites rendered."""
    text = readme.read_text()
    rendered = []
    for suite, (title, rows, summary, full) in SUITES.items():
        loaded = load(directory, suite)
        if "ptxc" not in loaded:
            continue
        found = rows(loaded)
        page = directory / f"{suite}.md"
        write_full(page, title, loaded, full(found))
        link = Path(os.path.relpath(page, readme.parent)).as_posix()
        body = f"{summary(found)}{capped_note(loaded)}\n\nEvery case: [{link}]({link})."
        text = replace_between(text, suite, body)
        rendered.append(suite)
    tuned = tuning_tables.tunings(directory)
    if tuned is not None:
        found = tuning_tables.rows(load(directory, "models"), tuned)
        text = replace_between(text, "tuning", tuning_tables.summary(found))
        rendered.append("tuning")
    built = build_tables.builds(directory)
    if built is not None:
        text = replace_between(text, "build", build_tables.summary(built))
        rendered.append("build")
    readme.write_text(text)
    return rendered
