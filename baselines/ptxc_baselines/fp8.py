"""FP8 E4M3 QDQ models scaled as NVIDIA's FP8 recipe for TensorRT scales
them (D122): each product's inputs quantized per tensor, their scale the
tensor's absolute maximum over E4M3's largest value, 448: an activation's
from ONNX Runtime's min-max calibration, a weight's from its values. ORT's
own FP8 scheme scales by standard deviations and saturates the weights'
outliers, which leaves its ResNet-50 no top-1 class right."""

import tempfile
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization.calibrate import CalibrationMethod, create_calibrator

#: The largest E4M3 value.
E4M3_MAX = 448.0

#: The ops that multiply on tensor cores, whose inputs are quantized.
PRODUCTS = ("Conv", "MatMul", "Gemm")


def scale_of(amax: float) -> np.float32:
    """The scale mapping `amax` to E4M3's largest value; 1 for an all-zero
    tensor."""
    return np.float32(amax / E4M3_MAX if amax > 0 else 1.0)


def to_e4m3(values: np.ndarray, scale: np.float32) -> np.ndarray:
    """`values / scale` in E4M3, rounded to nearest, clipped to its range."""
    scaled = np.clip(values.astype(np.float32) / scale, -E4M3_MAX, E4M3_MAX)
    return scaled.astype(ml_dtypes.float8_e4m3fn)


def activation_ranges(model: Path, reader: CalibrationDataReader) -> dict[str, float]:
    """Each product input's absolute maximum over the calibration data
    `reader` feeds `model`, from ORT's min-max calibrator."""
    with tempfile.TemporaryDirectory() as scratch:
        calibrator = create_calibrator(
            str(model),
            op_types_to_calibrate=list(PRODUCTS),
            augmented_model_path=str(Path(scratch) / "augmented.onnx"),
            calibrate_method=CalibrationMethod.MinMax,
        )
        calibrator.collect_data(reader)
        ranges = calibrator.compute_data()
    return {name: float(np.max(np.abs(ranges[name].range_value))) for name in ranges}


def add_qdq(model: onnx.ModelProto, ranges: dict[str, float]) -> None:
    """Quantizes each product's inputs in `model` in place: a weight stored
    in E4M3 and dequantized, an activation with a range quantized and
    dequantized, each tensor once however many products read it."""
    graph = model.graph
    weights = {initializer.name: initializer for initializer in graph.initializer}
    dequantized: dict[str, str] = {}
    nodes = []
    for node in graph.node:
        if node.op_type in PRODUCTS:
            for position, name in list(enumerate(node.input))[:2]:
                if name not in dequantized:
                    made = qdq_input(graph, weights, ranges, name)
                    if made is None:
                        continue
                    added, dequantized[name] = made
                    nodes.extend(added)
                node.input[position] = dequantized[name]
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    read = {name for node in graph.node for name in node.input}
    unread = [weight for name, weight in weights.items() if name not in read]
    for weight in unread:
        graph.initializer.remove(weight)


def qdq_input(
    graph: onnx.GraphProto,
    weights: dict[str, onnx.TensorProto],
    ranges: dict[str, float],
    name: str,
) -> tuple[list[onnx.NodeProto], str] | None:
    """The nodes quantizing and dequantizing the product input `name`, and
    the dequantized value's name: a weight stored in E4M3, an activation
    with a calibrated range quantized at run time; `None` for neither."""
    if name in weights:
        return qdq_weight(graph, weights, name)
    if name in ranges:
        return qdq_activation(name, scale_of(ranges[name]), graph)
    return None


def qdq_weight(
    graph: onnx.GraphProto, weights: dict[str, onnx.TensorProto], name: str
) -> tuple[list[onnx.NodeProto], str]:
    """The weight `name` stored in E4M3 and a node dequantizing it, and the
    dequantized value's name."""
    values = numpy_helper.to_array(weights[name])
    scale = scale_of(float(np.max(np.abs(values))))
    quantized = numpy_helper.from_array(to_e4m3(values, scale), f"{name}_e4m3")
    graph.initializer.append(quantized)
    scale_name = constant(graph, f"{name}_scale", np.array(scale, dtype=np.float32))
    out = f"{name}_dequantized"
    return [helper.make_node("DequantizeLinear", [quantized.name, scale_name], [out])], out


def qdq_activation(
    name: str, scale: np.float32, graph: onnx.GraphProto
) -> tuple[list[onnx.NodeProto], str]:
    """Nodes quantizing the activation `name` to E4M3 and back, and the
    dequantized value's name."""
    scale_name = constant(graph, f"{name}_scale", np.array(scale, dtype=np.float32))
    zero = helper.make_tensor(f"{name}_zero", TensorProto.FLOAT8E4M3FN, [], [0.0])
    graph.initializer.append(zero)
    quantized, out = f"{name}_e4m3", f"{name}_dequantized"
    return [
        helper.make_node("QuantizeLinear", [name, scale_name, zero.name], [quantized]),
        helper.make_node("DequantizeLinear", [quantized, scale_name, zero.name], [out]),
    ], out


def constant(graph: onnx.GraphProto, name: str, value: np.ndarray) -> str:
    """Adds `value` to `graph`'s initializers as `name`; its name."""
    graph.initializer.append(numpy_helper.from_array(value, name))
    return name
