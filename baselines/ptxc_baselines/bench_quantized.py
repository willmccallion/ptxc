"""The whole-model suite's quantized cases: int8 and FP8 QDQ files, timed on
TensorRT's explicit quantization, the baseline BENCHMARKING.md compares
ptxc with on them (D126).

PyTorch has no run of a QDQ file, and ONNX Runtime's CUDA execution
provider places some of their nodes on the CPU, which its CUDA graphs
refuse. TensorRT's outputs are checked as ptxc's are (D121): against the
f32 model's, straying no further than ONNX Runtime's CPU run of the same
file does, within a margin."""

import numpy as np

from . import bench_models, models, paths

#: How much further from f32 than ONNX Runtime a baseline may stray, at
#: the median and the 99th percentile, as `ptxc_testkit::quantized` allows
#: ptxc (D121).
MARGIN = 1.25


def error_spread(actual: np.ndarray, f32: np.ndarray) -> tuple[float, float]:
    """The median and 99th percentile of `actual`'s absolute errors from
    `f32`."""
    errors = np.abs(actual.astype(np.float64) - f32.astype(np.float64))
    median, p99 = np.percentile(errors, [50, 99])
    return float(median), float(p99)


def strays_further(
    actual: list[np.ndarray], ort: list[np.ndarray], f32: list[np.ndarray]
) -> str | None:
    """How the first output of `actual` straying from `f32` further than
    `ort`'s does, by more than `MARGIN`, strays, if one does."""
    for index, (ours, theirs, exact) in enumerate(zip(actual, ort, f32, strict=True)):
        mine, reference = error_spread(ours, exact), error_spread(theirs, exact)
        if any(m > r * MARGIN for m, r in zip(mine, reference, strict=True)):
            return (
                f"output {index} strays {mine[0]:.4f} and {mine[1]:.4f} from f32 "
                f"(median, p99), ONNX Runtime {reference[0]:.4f} and {reference[1]:.4f}"
            )
    return None


def ort_cpu_outputs(path, names: list[str], arrays: list[np.ndarray]) -> list[np.ndarray]:
    """ONNX Runtime's outputs of the file at `path` on the CPU, where it runs
    every node of a QDQ model."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, dict(zip(names, arrays, strict=True)))


def run_case(case: bench_models.ModelCase) -> tuple[dict[str, dict], list[str]]:
    """The quantized case timed on TensorRT, by its name, if its outputs
    stray from the f32 model's no further than ONNX Runtime's; or why it
    was not timed."""
    bench_models.configure_for_timing()
    spec = models.in_dtype(models.MODELS[case.model](), "f32")
    arrays = bench_models.case_inputs(case, spec)
    _, f32 = bench_models.torch_run(case, spec, arrays)
    bench_models.release_device_memory()
    path = paths.model_path(models.dtype_suffixed(case.model, case.dtype))
    ort = ort_cpu_outputs(path, spec.input_names, arrays)
    ran = bench_models.tensorrt_run(case, spec, arrays)
    problem = ran if isinstance(ran, str) else strays_further(ran[1], ort, f32)
    if problem is not None:
        return {}, [f"TensorRT: {problem}"]
    return {"tensorrt": bench_models.timed(case, ran[0])}, []
