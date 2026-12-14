"""`ptxc-baselines bench-models`: the whole-model suite of `bench/models.json`
on PyTorch eager, running the module each model was exported from, on
torch.compile, and on ONNX Runtime's CUDA execution provider and TensorRT, running the exported
file, each from a CUDA graph (BENCHMARKING.md). All are timed as
`ptxc-bench models` times ptxc: from inputs already on the device to
outputs on the device, queued on one stream between CUDA events. A
baseline is checked before it is timed: its outputs against PyTorch's,
within the tolerance of their type."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import gpu, models, paths, results, tensorrt_engines, timing

DEFINITION = paths.ROOT / "bench" / "models.json"

#: Each type's absolute and relative tolerance, as `ptxc-testkit` gives them
#: (TESTING.md).
TOLERANCES = {"f32": (1e-5, 1e-4), "f16": (1e-3, 1e-2)}

#: ONNX Runtime's log severity for errors alone.
ERRORS_ONLY = 3

#: Each model's longest reduction, which widens a tolerance by its square
#: root, as `ptxc_testkit::models` defines them.
LONGEST_REDUCTION = {"mlp": 784, "resnet50": 3 * 3 * 512, "bert-base": 3072, "gpt2": 3072}


@dataclass(frozen=True)
class ModelCase:
    """An exported model at one batch size."""

    model: str
    dtype: str
    batch: int
    sequence: int | None
    #: What each integer input holds, by its name, as `bench/models.json`
    #: gives it: `"zeros"`, `"ones"`, or `{"tokens": <vocabulary>}`.
    integer_inputs: dict = field(default_factory=dict, hash=False)

    @property
    def id(self) -> str:
        """Such as `models/resnet50/f16/b8`, or `models/gpt2/f16/b8/s512`
        for a model of sequences."""
        prefix = f"models/{self.model}/{self.dtype}/b{self.batch}"
        return prefix if self.sequence is None else f"{prefix}/s{self.sequence}"

    def params(self) -> dict:
        params = {"model": self.model, "dtype": self.dtype, "batch": self.batch}
        if self.sequence is not None:
            params["sequence"] = self.sequence
        return params


def cases() -> list[ModelCase]:
    """Every case the definition lists, in `ptxc-bench models`' order: each
    model in each of its types, at each batch size and sequence length."""
    definition = json.loads(DEFINITION.read_text())
    return [
        ModelCase(model["name"], dtype, batch, sequence, model.get("integer_inputs", {}))
        for model in definition["models"]
        for dtype in model["dtypes"]
        for batch in model["batches"]
        for sequence in model.get("sequences", [None])
    ]


def pattern(count: int) -> np.ndarray:
    """The float inputs' values, as `ptxc-bench models` makes them: steps of
    0.01 through [-1, 1), every 37th apart."""
    k = np.arange(count, dtype=np.int64)
    return (k % 200 * 37 % 200).astype(np.float32) / 100 - 1


#: The step between neighbouring token ids, as `ptxc-bench models` steps
#: them: a prime, so a sequence's tokens spread across the vocabulary.
TOKEN_STEP = 7919


def token_ids(count: int, vocabulary: int) -> np.ndarray:
    """`count` token ids, as `ptxc-bench models` makes them: `TOKEN_STEP`
    apart, wrapping around the vocabulary."""
    return np.arange(count, dtype=np.int64) * TOKEN_STEP % vocabulary


def filled(fill: str | dict, shape: tuple) -> np.ndarray:
    """An integer input of `shape` as `fill` says, as `ptxc-bench models`
    fills it."""
    if fill == "ones":
        return np.ones(shape, dtype=np.int64)
    if fill == "zeros":
        return np.zeros(shape, dtype=np.int64)
    return token_ids(math.prod(shape), fill["tokens"]).reshape(shape)


def case_inputs(case: ModelCase, spec: models.Export) -> list[np.ndarray]:
    """The inputs `ptxc-bench models` gives the case: float inputs the
    pattern, in the model's type, and integer inputs as the definition
    describes each."""
    sizes = {"batch": case.batch, "sequence": case.sequence}
    arrays = []
    for name, example, dims in zip(spec.input_names, spec.inputs, spec.dims, strict=True):
        shape = tuple(
            sizes[dims[axis]] if axis in dims else n for axis, n in enumerate(example.shape)
        )
        if example.is_floating_point():
            dtype = np.float16 if case.dtype == "f16" else np.float32
            arrays.append(pattern(math.prod(shape)).reshape(shape).astype(dtype))
        else:
            arrays.append(filled(case.integer_inputs[name], shape))
    return arrays


def within_tolerance(actual: np.ndarray, expected: np.ndarray, case: ModelCase) -> bool:
    """Whether `actual` is within the tolerance of the case's type, widened
    for its model's longest reduction, of `expected`."""
    atol, rtol = TOLERANCES[case.dtype]
    widen = math.sqrt(LONGEST_REDUCTION[case.model])
    actual, expected = actual.astype(np.float64), expected.astype(np.float64)
    return bool(np.allclose(actual, expected, rtol=rtol * widen, atol=atol * widen))


def torch_run(case: ModelCase, spec: models.Export, arrays: list[np.ndarray]):
    """PyTorch eager's launch of the case on the device, and its outputs."""
    return module_run(spec.module.to("cuda").eval(), arrays, calls=1)


#: torch.compile's mode: Inductor's kernels autotuned, replayed from CUDA
#: graphs, its documented fastest (BENCHMARKING.md).
COMPILE_MODE = "max-autotune"

#: The calls a compiled module takes before its outputs are read: the first
#: compiles it, and its CUDA graphs are recorded over the next.
COMPILED_CALLS = 3


def compiled_run(case: ModelCase, spec: models.Export, arrays: list[np.ndarray]):
    """torch.compile's launch of the case on the device, compiled for its
    shapes alone, and its outputs."""
    import torch

    torch._dynamo.reset()
    module = torch.compile(spec.module.to("cuda").eval(), mode=COMPILE_MODE, dynamic=False)
    return module_run(module, arrays, calls=COMPILED_CALLS)


def module_run(module, arrays: list[np.ndarray], calls: int):
    """A launch of `module` on `arrays` on the device, and its outputs after
    `calls` calls."""
    import torch

    tensors = [torch.from_numpy(array).to("cuda") for array in arrays]

    def launch():
        with torch.no_grad():
            return module(*tensors)

    for _ in range(calls):
        outputs = launch()
    outputs = (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)
    return launch, [output.float().cpu().numpy() for output in outputs]


def ort_provider(stream: int) -> dict[str, str]:
    """The CUDA execution provider's options: CUDA graphs, PyTorch's stream
    `stream` to queue on, and TF32 off, which ONNX Runtime turns on by
    default and BENCHMARKING.md keeps off for f32."""
    return {
        "device_id": "0",
        "enable_cuda_graph": "1",
        "user_compute_stream": str(stream),
        "use_tf32": "0",
    }


def ort_run(case: ModelCase, arrays: list[np.ndarray], output_shapes: list[tuple]):
    """ONNX Runtime's launch of the case's exported file on the device, with
    CUDA graphs, queued on PyTorch's current stream without waiting, and its
    outputs; or why it would not run on the GPU."""
    import onnxruntime as ort
    import torch

    path = paths.model_path(models.dtype_suffixed(case.model, case.dtype))
    provider = ort_provider(torch.cuda.current_stream().cuda_stream)
    session = ort.InferenceSession(str(path), providers=[("CUDAExecutionProvider", provider)])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        return f"ONNX Runtime ran on {session.get_providers()}, not the CUDA provider"
    binding = session.io_binding()
    for meta, array in zip(session.get_inputs(), arrays, strict=True):
        binding.bind_ortvalue_input(meta.name, ort.OrtValue.ortvalue_from_numpy(array, "cuda", 0))
    element = np.float16 if case.dtype == "f16" else np.float32
    outputs = [
        ort.OrtValue.ortvalue_from_shape_and_type(shape, element, "cuda", 0)
        for shape in output_shapes
    ]
    for meta, value in zip(session.get_outputs(), outputs, strict=True):
        binding.bind_ortvalue_output(meta.name, value)
    options = ort.RunOptions()
    options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def launch():
        session.run_with_iobinding(binding, options)

    launch()
    torch.cuda.synchronize()
    return launch, [value.numpy().astype(np.float32) for value in outputs]


def timed(case: ModelCase, launch: Callable[[], object]) -> dict:
    """The case's results entry: `launch` timed between readings of the GPU's
    state."""
    before = gpu.state()
    series = timing.time(launch)
    after = gpu.state()
    return results.case(case.id, case.params(), (before, after), series)


def configure_for_timing() -> None:
    """Sets PyTorch's numerics for timing: f32 accumulation without TF32,
    as for its references, but cuDNN free to time its algorithms and keep
    the fastest, as in production and as `bench-conv` runs it, rather than
    held to deterministic ones."""
    import torch

    from .torch_reference import accumulate_in_f32

    accumulate_in_f32()
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def tensorrt_run(case: ModelCase, spec: models.Export, arrays: list[np.ndarray]):
    """TensorRT's launch of the case's exported file on the device, from a
    CUDA graph on PyTorch's current stream, and its outputs; or why
    TensorRT would not build it."""
    path = paths.model_path(models.dtype_suffixed(case.model, case.dtype))
    inputs = dict(zip(spec.input_names, arrays, strict=True))
    try:
        return tensorrt_engines.engine_run(path, inputs, spec.output_names)
    except tensorrt_engines.BuildError as error:
        return str(error)


def mismatch(actual: list[np.ndarray], expected: list[np.ndarray], case: ModelCase) -> str | None:
    """How the first output of `actual` outside the case's tolerance of
    `expected` differs from it, if one is."""
    for index, (ours, theirs) in enumerate(zip(actual, expected, strict=True)):
        if not within_tolerance(ours, theirs, case):
            gap = float(np.abs(ours - theirs).max())
            return f"output {index} is {gap} from PyTorch's"
    return None


def run_case(case: ModelCase) -> tuple[dict[str, dict], list[str]]:
    """The case timed on PyTorch eager and on each baseline whose outputs
    are within the case's tolerance of PyTorch's, each framework's results
    entry by its name; and why each other baseline was not timed. Each
    baseline's state is released before the next is built."""
    configure_for_timing()
    spec = models.in_dtype(models.MODELS[case.model](), case.dtype)
    arrays = case_inputs(case, spec)
    torch_launch, expected = torch_run(case, spec, arrays)
    entries = {"pytorch": timed(case, torch_launch)}
    del torch_launch
    release_device_memory()
    shapes = [output.shape for output in expected]
    baselines = {
        "torch-compile": ("torch.compile", lambda: compiled_run(case, spec, arrays)),
        "ort": ("ONNX Runtime", lambda: ort_run(case, arrays, shapes)),
        "tensorrt": ("TensorRT", lambda: tensorrt_run(case, spec, arrays)),
    }
    problems = []
    for name, (label, run_baseline) in baselines.items():
        entry, problem = checked_and_timed(case, run_baseline, expected)
        release_device_memory()
        if problem is not None:
            problems.append(f"{label}: {problem}")
            continue
        entries[name] = entry
    return entries, problems


def checked_and_timed(case: ModelCase, run_baseline, expected: list[np.ndarray]):
    """The results entry of the baseline `run_baseline` builds, if its
    outputs are within the case's tolerance of `expected`; or why it was not
    timed. Its launch is dropped on return."""
    ran = run_baseline()
    problem = ran if isinstance(ran, str) else mismatch(ran[1], expected, case)
    if problem is not None:
        return None, problem
    return timed(case, ran[0]), None


def release_device_memory() -> None:
    """Frees what the last baseline left on the device, so the next builds
    with the GPU's memory to itself: objects only reference cycles still
    reach, torch.compile's compiled code and the pools of its CUDA graphs,
    and the blocks PyTorch's allocator caches, which TensorRT and ONNX
    Runtime, allocating outside it, cannot use."""
    import gc

    import torch

    gc.collect()
    torch._dynamo.reset()
    torch.cuda.empty_cache()


def run(out: Path, only: str | None) -> list[str]:
    """Times every selected case on each framework and writes each one's
    results under `out`; the checks that failed."""
    gpu.ensure_idle()
    import onnxruntime as ort
    import torch

    from . import bench_quantized, quantize

    ort.set_default_logger_severity(ERRORS_ONLY)

    selected = [case for case in cases() if only is None or only in case.id]
    found: dict[str, list[dict]] = {}
    failed = []
    for index, case in enumerate(selected):
        print(f"[{index + 1}/{len(selected)}] {case.id}", flush=True)
        run_one = bench_quantized.run_case if case.dtype in quantize.KINDS else run_case
        entries, problems = run_one(case)
        failed += [f"{case.id}: {problem}" for problem in problems]
        for name, entry in entries.items():
            found.setdefault(name, []).append(entry)
    environment = gpu.identity()
    versions = {
        "pytorch": torch.__version__,
        "torch-compile": f"{torch.__version__} {COMPILE_MODE}",
        "ort": f"{ort.__version__} cuda",
        "tensorrt": tensorrt_engines.trt.__version__,
    }
    for name, entries in found.items():
        framework = results.framework(name, versions[name], paths.ROOT)
        results.write(out / f"models-{name}.json", "models", framework, environment, entries)
    return failed
