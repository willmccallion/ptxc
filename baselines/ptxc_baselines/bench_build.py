"""`ptxc-baselines bench-build`: how long TensorRT takes to build each case
of `bench/models.json` into an engine, against `ptxc-bench build`
(BENCHMARKING.md, D128). Each case is built at TensorRT's default
optimization level, 3, and at level 5, the level whose engines the
whole-model suite times, from parsing the ONNX file to the serialized
engine, as `trtexec` reports a build. A serialized engine holds machine
code, so it is ready to run once deserialized."""

from pathlib import Path

import onnx

from . import bench_models, gpu, models, paths, results, tensorrt_engines

#: The optimization levels each case is built at: TensorRT's default, and
#: the timed engines' (D125).
LEVELS = (3, tensorrt_engines.OPTIMIZATION_LEVEL)


def input_shapes(path: Path, case: bench_models.ModelCase) -> dict[str, tuple[int, ...]]:
    """Each input of the ONNX file at `path` and its shape for `case`, its
    named dims bound to the case's batch and sequence length."""
    sizes = {"batch": case.batch, "sequence": case.sequence}
    graph = onnx.load(str(path), load_external_data=False).graph
    initializers = {tensor.name for tensor in graph.initializer}
    return {
        graph_input.name: tuple(
            sizes[dim.dim_param] if dim.dim_param else dim.dim_value
            for dim in graph_input.type.tensor_type.shape.dim
        )
        for graph_input in graph.input
        if graph_input.name not in initializers
    }


def build_case(case: bench_models.ModelCase) -> dict:
    """The case's results entry: its engine's build time at each level."""
    path = paths.model_path(models.dtype_suffixed(case.model, case.dtype))
    shapes = input_shapes(path, case)
    seconds = {
        f"level_{level}_seconds": tensorrt_engines.build(path, shapes, level).seconds
        for level in LEVELS
    }
    return {"id": case.id, "params": case.params(), **seconds}


def run(out: Path, only: str | None) -> list[str]:
    """Builds every selected case at each level and writes how long each
    took under `out`; the cases TensorRT could not build."""
    gpu.ensure_idle()
    selected = [case for case in bench_models.cases() if only is None or only in case.id]
    built, failed = [], []
    for index, case in enumerate(selected):
        print(f"[{index + 1}/{len(selected)}] {case.id}", flush=True)
        try:
            built.append(build_case(case))
        except tensorrt_engines.BuildError as error:
            failed.append(f"{case.id}: {error}")
    version = tensorrt_engines.trt.__version__
    framework = results.framework("tensorrt", version, paths.ROOT)
    results.write(out / "build-tensorrt.json", "build", framework, gpu.identity(), built)
    return failed
