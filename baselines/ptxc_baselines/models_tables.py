"""The whole-model suite's tables: ptxc's graphed executor against PyTorch
eager and ONNX Runtime's CUDA execution provider, by model, type and batch
size, with ptxc's host copies beside them."""

from dataclasses import dataclass

from .tables import NONE, Results, Timing, speed, table

#: The baselines' framework names.
PYTORCH, ORT = "pytorch", "ort"

#: The ids of ptxc's copies of a case's inputs and outputs end so.
UPLOAD, DOWNLOAD = "/upload", "/download"


@dataclass(frozen=True)
class Row:
    """One model at one batch size: its parameters, each framework's
    timing, and ptxc's copies."""

    params: dict
    ptxc: Timing
    pytorch: Timing | None
    ort: Timing | None
    upload: Timing | None
    download: Timing | None

    def throughput(self) -> float:
        """ptxc's samples per second."""
        return self.params["batch"] / (self.ptxc.median_us * 1e-6)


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
            timing(PYTORCH, case),
            timing(ORT, case),
            ptxc.timings.get(case + UPLOAD),
            ptxc.timings.get(case + DOWNLOAD),
        )
        for case, run in ptxc.timings.items()
        if not case.endswith((UPLOAD, DOWNLOAD))
    ]


def milliseconds(timing: Timing | None) -> str:
    """`timing`'s median in milliseconds."""
    return NONE if timing is None else f"{timing.median_us / 1000:,.2f}"


def times(ratio: float | None) -> str:
    """How many times as fast, such as `1.25x`."""
    return NONE if ratio is None else f"{ratio:.2f}x"


def label(row: Row) -> str:
    """The model's name, with its sequence length if it has one."""
    sequence = row.params.get("sequence")
    return row.params["model"] if sequence is None else f"{row.params['model']}, {sequence} tokens"


def summary(found: list[Row]) -> str:
    """Each model, type and batch size: each framework's time, ptxc's speed
    against each baseline, its throughput, and its copies."""
    header = [
        "Model",
        "Type",
        "Batch",
        "ptxc ms",
        "PyTorch ms",
        "ORT ms",
        "vs PyTorch",
        "vs ORT",
        "ptxc samples/s",
        "Copies ms",
    ]
    body = [
        [
            label(row),
            row.params["dtype"],
            str(row.params["batch"]),
            milliseconds(row.ptxc),
            milliseconds(row.pytorch),
            milliseconds(row.ort),
            times(speed(row.ptxc, row.pytorch)),
            times(speed(row.ptxc, row.ort)),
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

    header = ["Model", "Type", "Batch", "ptxc ms", "p10 to p90", "PyTorch ms", "p10 to p90"]
    header += ["ORT ms", "p10 to p90", "Upload ms", "Download ms"]
    body = [
        [
            label(row),
            row.params["dtype"],
            str(row.params["batch"]),
            milliseconds(row.ptxc),
            spread(row.ptxc),
            milliseconds(row.pytorch),
            spread(row.pytorch),
            milliseconds(row.ort),
            spread(row.ort),
            milliseconds(row.upload),
            milliseconds(row.download),
        ]
        for row in found
    ]
    return table(header, body)
