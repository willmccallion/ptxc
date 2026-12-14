"""The whole-model suite's tables: ptxc's graphed executor against PyTorch
eager, torch.compile, ONNX Runtime's CUDA execution provider and TensorRT,
by model, type, batch size and sequence length, with ptxc's host copies
beside them. Quantized cases have TensorRT alone to compare with (D126)."""

from dataclasses import dataclass

from .tables import NONE, Results, Timing, mark, speed, table

#: The baselines, by framework name, with the names their columns take.
BASELINES = {
    "pytorch": "PyTorch",
    "torch-compile": "torch.compile",
    "ort": "ORT",
    "tensorrt": "TensorRT",
}

#: The ids of ptxc's copies of a case's inputs and outputs end so.
UPLOAD, DOWNLOAD = "/upload", "/download"


@dataclass(frozen=True)
class Row:
    """One case: its parameters, ptxc's timing and each baseline's by
    framework name, and ptxc's copies."""

    params: dict
    ptxc: Timing
    baselines: dict[str, Timing | None]
    upload: Timing | None
    download: Timing | None

    def throughput(self) -> float:
        """ptxc's samples per second."""
        return self.params["batch"] / (self.ptxc.median_us * 1e-6)

    def fastest_baseline(self) -> Timing | None:
        """The baseline that ran the case fastest, if any ran it."""
        timed = [timing for timing in self.baselines.values() if timing is not None]
        return min(timed, key=lambda timing: timing.median_us, default=None)


def rows(loaded: dict[str, Results]) -> list[Row]:
    """Every case ptxc ran, in its file's order, its copies beside it."""
    ptxc = loaded["ptxc"]

    def timing(framework: str, case: str) -> Timing | None:
        results = loaded.get(framework)
        return None if results is None else results.timings.get(case)

    return [
        Row(
            ptxc.params[case],
            run,
            {name: timing(name, case) for name in BASELINES},
            ptxc.timings.get(case + UPLOAD),
            ptxc.timings.get(case + DOWNLOAD),
        )
        for case, run in ptxc.timings.items()
        if not case.endswith((UPLOAD, DOWNLOAD))
    ]


def milliseconds(timing: Timing | None) -> str:
    """`timing`'s median in milliseconds, marked if the GPU capped it."""
    return NONE if timing is None else f"{timing.median_us / 1000:,.2f}{mark(timing)}"


def times(ratio: float | None) -> str:
    """How many times as fast, such as `1.25x`."""
    return NONE if ratio is None else f"{ratio:.2f}x"


def label(row: Row) -> str:
    """The model's name, with its sequence length if it has one."""
    sequence = row.params.get("sequence")
    return row.params["model"] if sequence is None else f"{row.params['model']}, {sequence} tokens"


def summary(found: list[Row]) -> str:
    """Each case: every framework's time, ptxc's speed against the fastest
    baseline, its throughput, and its copies."""
    header = ["Model", "Type", "Batch", "ptxc ms"]
    header += [f"{name} ms" for name in BASELINES.values()]
    header += ["vs fastest", "ptxc samples/s", "Copies ms"]
    body = [
        [
            label(row),
            row.params["dtype"],
            str(row.params["batch"]),
            milliseconds(row.ptxc),
            *(milliseconds(timing) for timing in row.baselines.values()),
            times(speed(row.ptxc, row.fastest_baseline())),
            f"{row.throughput():,.0f}",
            copies(row),
        ]
        for row in found
    ]
    return table(header, body)


def copies(row: Row) -> str:
    """ptxc's copy of the inputs in and the outputs out, together."""
    if row.upload is None or row.download is None:
        return NONE
    return f"{(row.upload.median_us + row.download.median_us) / 1000:,.2f}"


def full(found: list[Row]) -> str:
    """Every case with each framework's median and spread."""

    def spread(timing: Timing | None) -> str:
        if timing is None:
            return NONE
        return f"{timing.p10_us / 1000:,.2f} to {timing.p90_us / 1000:,.2f}"

    header = ["Model", "Type", "Batch", "ptxc ms", "p10 to p90"]
    for name in BASELINES.values():
        header += [f"{name} ms", "p10 to p90"]
    header += ["Upload ms", "Download ms"]
    body = []
    for row in found:
        cells = [label(row), row.params["dtype"], str(row.params["batch"])]
        for timing in (row.ptxc, *row.baselines.values()):
            cells += [milliseconds(timing), spread(timing)]
        body.append([*cells, milliseconds(row.upload), milliseconds(row.download)])
    return table(header, body)
