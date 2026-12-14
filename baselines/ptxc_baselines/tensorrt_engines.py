"""TensorRT engines of the timed models: the same ONNX file ptxc and ONNX
Runtime read, built for one case's shapes and run from inputs already on
the device, its enqueue captured in a CUDA graph (BENCHMARKING.md, D125).

Networks are strongly typed, so each tensor keeps the type the ONNX file
gives it: TensorRT 11 has no flags that lower precision, and a QDQ file's
quantization is explicit. TF32 is off, as for every f32 baseline."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorrt as trt

#: The builder's optimization level: 5, its most thorough, which searches
#: the most tactics for the timed engines (D125).
OPTIMIZATION_LEVEL = 5

#: The torch type of each engine output type the target models give.
OUTPUT_TYPES = {trt.DataType.FLOAT: "float32", trt.DataType.HALF: "float16"}


class BuildError(Exception):
    """TensorRT refused to parse or build a model."""


@dataclass(frozen=True)
class Built:
    """A serialized engine and the wall-clock seconds its build took."""

    plan: bytes
    seconds: float


def build(path: Path, shapes: dict[str, tuple[int, ...]], level: int) -> Built:
    """The ONNX file at `path` built into an engine for inputs of `shapes`,
    by name, at optimization `level`; timed from parsing the file to the
    serialized engine, as `trtexec` reports its build."""
    logger = trt.Logger(trt.Logger.ERROR)
    began = time.monotonic()
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        errors = [parser.get_error(index).desc() for index in range(parser.num_errors)]
        raise BuildError(f"TensorRT cannot parse {path}: {errors}")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = level
    config.add_optimization_profile(fixed_profile(builder, shapes))
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise BuildError(f"TensorRT cannot build {path} for {shapes}")
    return Built(bytes(plan), time.monotonic() - began)


def fixed_profile(builder: trt.Builder, shapes: dict[str, tuple[int, ...]]):
    """An optimization profile allowing each input only its shape, as ptxc
    compiles a model for one batch size and sequence length."""
    profile = builder.create_optimization_profile()
    for name, shape in shapes.items():
        profile.set_shape(name, shape, shape, shape)
    return profile


@dataclass
class CapturedEngine:
    """An engine's enqueue captured in a CUDA graph, with everything the
    graph's pointers reach, which must outlive its replays. Fields are
    released in order, so the context goes before its engine, as TensorRT
    requires."""

    graph: object
    context: object
    engine: object
    inputs: dict
    outputs: list

    def launch(self) -> None:
        """Replays the enqueue on PyTorch's current stream."""
        self.graph.replay()


def engine_run(
    path: Path, inputs: dict[str, np.ndarray], output_names: list[str]
) -> tuple[Callable[[], None], list[np.ndarray]]:
    """A launch of the engine built from `path` for `inputs`, replaying its
    enqueue from a CUDA graph on PyTorch's current stream, and the outputs
    named `output_names` after one replay."""
    import torch

    shapes = {name: array.shape for name, array in inputs.items()}
    built = build(path, shapes, OPTIMIZATION_LEVEL)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(built.plan)
    context = engine.create_execution_context()
    device_inputs = {name: torch.from_numpy(array).cuda() for name, array in inputs.items()}
    for name, tensor in device_inputs.items():
        context.set_input_shape(name, tuple(tensor.shape))
        context.set_tensor_address(name, tensor.data_ptr())
    outputs = [output_tensor(engine, context, name) for name in output_names]
    # TensorRT allocates what an enqueue needs on its first, outside a capture.
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    captured = CapturedEngine(graph, context, engine, device_inputs, outputs)
    captured.launch()
    torch.cuda.synchronize()
    return captured.launch, [output.float().cpu().numpy() for output in outputs]


def output_tensor(engine, context, name: str):
    """A device tensor for the output `name`, bound to `context`."""
    import torch

    dtype = getattr(torch, OUTPUT_TYPES[engine.get_tensor_dtype(name)])
    tensor = torch.empty(tuple(context.get_tensor_shape(name)), dtype=dtype, device="cuda")
    context.set_tensor_address(name, tensor.data_ptr())
    return tensor
