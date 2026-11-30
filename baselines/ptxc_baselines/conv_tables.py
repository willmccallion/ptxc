"""The convolution sweep's tables: ptxc against PyTorch with cuDNN, each in
NCHW and in channels-last, and ptxc's channels-last speed-up, by batch
size."""

from dataclasses import dataclass

from .tables import NONE, Results, Timing, geomean, microseconds, percent, speed, table

#: The baselines' framework names: NCHW, and channels-last.
NCHW, CHANNELS_LAST = "pytorch", "pytorch-channels-last"

#: ptxc's framework name for its channels-last layers (D92).
PTXC_CHANNELS_LAST = "ptxc-channels-last"


@dataclass(frozen=True)
class Row:
    """One layer at one batch size: its parameters and each framework's
    timing."""

    case: str
    params: dict
    ptxc: Timing
    ptxc_channels_last: Timing | None
    nchw: Timing | None
    channels_last: Timing | None

    def rate(self) -> float:
        """ptxc's throughput in TFLOP/s, two operations per multiply-add of
        the direct convolution."""
        params = self.params
        side = (params["size"] + 2 * params["pad"] - params["kernel"]) // params["stride"] + 1
        outputs = params["batch"] * params["features"] * side * side
        operations = 2 * outputs * params["channels"] * params["kernel"] ** 2
        return operations / (self.ptxc.median_us * 1e6)


def rows(loaded: dict[str, Results]) -> list[Row]:
    """Every layer ptxc ran, in its file's order."""
    ptxc, ptxc_channels_last = loaded["ptxc"], loaded.get(PTXC_CHANNELS_LAST)
    nchw, channels_last = loaded.get(NCHW), loaded.get(CHANNELS_LAST)

    def baseline(results: Results | None, case: str) -> Timing | None:
        return None if results is None else results.timings.get(case)

    return [
        Row(
            case,
            ptxc.params[case],
            timing,
            baseline(ptxc_channels_last, case),
            baseline(nchw, case),
            baseline(channels_last, case),
        )
        for case, timing in ptxc.timings.items()
    ]


def batches(found: list[Row]) -> dict[int, list[Row]]:
    """`found` by batch size, in order of first appearance."""
    grouped: dict[int, list[Row]] = {}
    for row in found:
        grouped.setdefault(row.params["batch"], []).append(row)
    return grouped


def ratios(found: list[Row], ours: str, theirs: str) -> list[float]:
    """The speed of each layer's `ours` timing against its `theirs`, on each
    layer that has both."""
    pairs = [(getattr(row, ours), getattr(row, theirs)) for row in found]
    timings = [speed(mine, other) for mine, other in pairs if mine is not None]
    return [ratio for ratio in timings if ratio is not None]


def slowest(found: list[Row]) -> str:
    """The layer ptxc runs slowest on against cuDNN in NCHW, and how."""
    against = [(speed(row.ptxc, row.nchw), row) for row in found if row.nchw]
    if not against:
        return NONE
    ratio, row = min(against, key=lambda pair: pair[0])
    return f"{row.params['layer']} ({percent(ratio)})"


def summary(found: list[Row]) -> str:
    """By batch size: ptxc's geometric-mean percentage of cuDNN's
    throughput in each layout, its channels-last speed-up over its NCHW,
    the layers it wins in NCHW, and its slowest."""
    header = [
        "Batch",
        "Layers",
        "% of cuDNN NCHW",
        "Channels-last: % of cuDNN channels-last",
        "Channels-last speed-up",
        "Faster than NCHW",
        "Slowest against NCHW",
    ]
    body = []
    for batch, rows in batches(found).items():
        against = ratios(rows, "ptxc", "nchw")
        faster = sum(1 for ratio in against if ratio >= 1)
        speedup = geomean(ratios(rows, "ptxc_channels_last", "ptxc"))
        body.append(
            [
                str(batch),
                str(len(rows)),
                percent(geomean(against)),
                percent(geomean(ratios(rows, "ptxc_channels_last", "channels_last"))),
                NONE if speedup is None else f"{speedup:.2f}x",
                f"{faster} of {len(against)}",
                slowest(rows),
            ]
        )
    return table(header, body)


def full(found: list[Row]) -> str:
    """Every layer, a section per batch size: each layout's ptxc time,
    cuDNN's, and ptxc's percentage of cuDNN's throughput."""
    header = ["Layer", "ptxc µs", "TFLOP/s", "cuDNN µs", "%"]
    header += ["ptxc channels-last µs", "cuDNN channels-last µs", "%"]
    sections = []
    for batch, rows in batches(found).items():
        body = [
            [
                row.params["layer"],
                microseconds(row.ptxc),
                f"{row.rate():.2f}",
                microseconds(row.nchw),
                percent(speed(row.ptxc, row.nchw)),
                microseconds(row.ptxc_channels_last),
                microseconds(row.channels_last),
                percent(
                    None
                    if row.ptxc_channels_last is None
                    else speed(row.ptxc_channels_last, row.channels_last)
                ),
            ]
            for row in rows
        ]
        sections.append(f"## Batch {batch}\n\n" + table(header, body))
    return "\n\n".join(sections)
