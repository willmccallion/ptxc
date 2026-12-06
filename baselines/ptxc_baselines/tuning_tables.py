"""The tuning tables: each model case ptxc tuned, its default and tuned
times and how long its tuning took, against TVM's MetaSchedule tuning the
same file for the same trials (D108)."""

import json
from dataclasses import dataclass
from pathlib import Path

from .models_tables import label, milliseconds, times
from .tables import NONE, RenderError, Results, Timing, speed, table

#: The frameworks the models suite records tuned runs as.
PTXC, PTXC_TUNED, TVM = "ptxc", "ptxc-tuned", "tvm-metaschedule"

#: The file `ptxc-bench tune` writes, and the schema it follows.
TUNE_FILE, SCHEMA = "tune-ptxc.json", 1


@dataclass(frozen=True)
class Tuning:
    """What tuning a case took: the trials measured and the wall time."""

    trials: int
    seconds: float


@dataclass(frozen=True)
class Row:
    """One case: ptxc's default and tuned times and tuning, and TVM's."""

    params: dict
    default: Timing
    tuned: Timing
    ptxc: Tuning
    tvm: Timing | None
    tvm_tuning: Tuning | None


def tunings(directory: Path) -> dict[str, Tuning] | None:
    """Each case's tuning by id from `directory`'s `tune-ptxc.json`, or none
    where the run has none; refused if it may not be published."""
    path = directory / TUNE_FILE
    if not path.is_file():
        return None
    document = json.loads(path.read_text())
    if document.get("schema") != SCHEMA:
        raise RenderError(f"{TUNE_FILE}: schema {document.get('schema')}, not {SCHEMA}")
    if document["framework"]["dirty"]:
        raise RenderError(f"{TUNE_FILE}: run from uncommitted changes")
    return {
        case["id"]: Tuning(case["trials"], case["tuning_seconds"]) for case in document["cases"]
    }


def rows(models: dict[str, Results], tuned: dict[str, Tuning]) -> list[Row]:
    """Every case ptxc tuned and timed both ways, in the tuning's order."""
    default, ptxc_tuned, tvm = models[PTXC], models[PTXC_TUNED], models.get(TVM)
    found = []
    for case, tuning in tuned.items():
        if case not in default.timings or case not in ptxc_tuned.timings:
            continue
        tvm_timing = None if tvm is None else tvm.timings.get(case)
        tvm_tuning = None
        if tvm_timing is not None:
            params = tvm.params[case]
            tvm_tuning = Tuning(params["trials"], params["tuning_seconds"])
        found.append(
            Row(
                default.params[case],
                default.timings[case],
                ptxc_tuned.timings[case],
                tuning,
                tvm_timing,
                tvm_tuning,
            )
        )
    return found


def seconds(tuning: Tuning | None) -> str:
    """How long tuning took, in seconds."""
    return NONE if tuning is None else f"{tuning.seconds:,.0f}"


def summary(found: list[Row]) -> str:
    """Each case: ptxc's default and tuned times and its speed-up, TVM's
    tuned time and ptxc's speed against it, and each tuning's trials and
    wall time."""
    header = ["Model", "Type", "Batch", "Default ms", "Tuned ms", "Speed-up", "TVM ms"]
    header += ["vs TVM", "Trials", "ptxc tuning s", "TVM trials", "TVM tuning s"]
    body = [
        [
            label(row),
            row.params["dtype"],
            str(row.params["batch"]),
            milliseconds(row.default),
            milliseconds(row.tuned),
            times(speed(row.tuned, row.default)),
            milliseconds(row.tvm),
            times(speed(row.tuned, row.tvm)),
            f"{row.ptxc.trials:,}",
            seconds(row.ptxc),
            NONE if row.tvm_tuning is None else f"{row.tvm_tuning.trials:,}",
            seconds(row.tvm_tuning),
        ]
        for row in found
    ]
    return table(header, body)
