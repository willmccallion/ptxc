"""The build table: how long each case takes from its ONNX file to a model
ready to run, ptxc's compile and load against TensorRT's engine builds at
optimization levels 3 and 5 (D128)."""

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from .models_tables import label, times
from .tables import NONE, RenderError, table

#: The files `ptxc-bench build` and `ptxc-baselines bench-build` write, and
#: the schema both follow.
PTXC_FILE, TENSORRT_FILE, SCHEMA = "build-ptxc.json", "build-tensorrt.json", 1


@dataclass(frozen=True)
class Row:
    """One case: ptxc's median compile and load, and TensorRT's builds."""

    params: dict
    compile_seconds: float
    load_seconds: float
    level_3_seconds: float | None
    level_5_seconds: float | None

    def ptxc_seconds(self) -> float:
        """ptxc's time to a model ready to run."""
        return self.compile_seconds + self.load_seconds


def read(path: Path) -> list[dict] | None:
    """The cases of the build results at `path`, or none where the run has
    none; refused if they may not be published."""
    if not path.is_file():
        return None
    document = json.loads(path.read_text())
    if document.get("schema") != SCHEMA:
        raise RenderError(f"{path.name}: schema {document.get('schema')}, not {SCHEMA}")
    if document["framework"]["dirty"]:
        raise RenderError(f"{path.name}: run from uncommitted changes")
    return document["cases"]


def builds(directory: Path) -> list[Row] | None:
    """Every case ptxc built, in its file's order, with TensorRT's builds of
    it; none where the run built nothing."""
    ptxc = read(directory / PTXC_FILE)
    if ptxc is None:
        return None
    tensorrt = {case["id"]: case for case in read(directory / TENSORRT_FILE) or []}
    found = []
    for case in ptxc:
        engine = tensorrt.get(case["id"], {})
        found.append(
            Row(
                case["params"],
                statistics.median(case["compile_seconds"]),
                statistics.median(case["load_seconds"]),
                engine.get("level_3_seconds"),
                engine.get("level_5_seconds"),
            )
        )
    return found


def seconds(value: float | None) -> str:
    """A wall time in seconds."""
    return NONE if value is None else f"{value:,.1f}"


def ratio(theirs: float | None, ours: float) -> str:
    """How many times as fast ptxc is ready, such as `2.50x`."""
    return times(None if theirs is None else theirs / ours)


def summary(found: list[Row]) -> str:
    """Each case: ptxc's compile, load and total, TensorRT's builds, and
    how many times as fast ptxc is ready as each."""
    header = ["Model", "Type", "Batch", "ptxc compile s", "ptxc load s", "ptxc total s"]
    header += ["TensorRT level 3 s", "TensorRT level 5 s", "vs level 3", "vs level 5"]
    body = [
        [
            label(row),
            row.params["dtype"],
            str(row.params["batch"]),
            seconds(row.compile_seconds),
            seconds(row.load_seconds),
            seconds(row.ptxc_seconds()),
            seconds(row.level_3_seconds),
            seconds(row.level_5_seconds),
            ratio(row.level_3_seconds, row.ptxc_seconds()),
            ratio(row.level_5_seconds, row.ptxc_seconds()),
        ]
        for row in found
    ]
    return table(header, body)
