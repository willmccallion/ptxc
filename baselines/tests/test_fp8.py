"""FP8 QDQ models scaled by each product input's absolute maximum."""

from collections import Counter

import ml_dtypes
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from ptxc_baselines import fp8

#: Columns in the test products' inputs.
WIDTH = 8


def products(weight: np.ndarray, *, shared_input: bool) -> onnx.ModelProto:
    """`y = x @ w` and `z = x @ x'` (`x'` the transpose) when `shared_input`,
    else `y` alone; `x: f32[2, WIDTH]`."""
    nodes = [helper.make_node("MatMul", ["x", "w"], ["y"])]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, weight.shape[1]])]
    if shared_input:
        nodes += [
            helper.make_node("Transpose", ["x"], ["xt"]),
            helper.make_node("MatMul", ["x", "xt"], ["z"]),
        ]
        outputs.append(helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 2]))
    graph = helper.make_graph(
        nodes,
        "products",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, WIDTH])],
        outputs,
        [numpy_helper.from_array(weight, "w")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


def ramp() -> np.ndarray:
    return np.linspace(-1.0, 1.0, WIDTH * 4, dtype=np.float32).reshape(WIDTH, 4)


def run(model: onnx.ModelProto, x: np.ndarray) -> list[np.ndarray]:
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, {"x": x})


def test_a_scale_maps_the_maximum_to_e4m3s_largest_value():
    assert fp8.scale_of(896.0) == np.float32(2.0)
    assert fp8.scale_of(0.0) == np.float32(1.0)


def test_values_past_the_maximum_saturate_rather_than_overflow():
    stored = fp8.to_e4m3(np.array([1000.0, -1000.0], dtype=np.float32), np.float32(1.0))

    assert stored.dtype == ml_dtypes.float8_e4m3fn
    assert stored.astype(np.float32).tolist() == [448.0, -448.0]


def test_a_weight_is_stored_in_e4m3_in_place_of_its_f32_values():
    model = products(ramp(), shared_input=False)

    fp8.add_qdq(model, {"x": 1.0})

    stored = {tensor.name: tensor.data_type for tensor in model.graph.initializer}
    assert "w" not in stored
    assert stored["w_e4m3"] == TensorProto.FLOAT8E4M3FN
    onnx.checker.check_model(model, full_check=True)


def test_a_tensor_two_products_read_is_quantized_once():
    model = products(ramp(), shared_input=True)

    fp8.add_qdq(model, {"x": 1.0, "xt": 1.0})

    ops = Counter(node.op_type for node in model.graph.node)
    assert ops["QuantizeLinear"] == 2, ops
    assert ops["DequantizeLinear"] == 3, ops


def test_an_input_without_a_range_stays_in_f32():
    model = products(ramp(), shared_input=False)

    fp8.add_qdq(model, {})

    assert [node.op_type for node in model.graph.node] == ["DequantizeLinear", "MatMul"]
    assert model.graph.node[1].input[0] == "x"


def test_the_quantized_product_stays_within_e4m3s_rounding_of_f32():
    weight = ramp()
    x = np.random.default_rng(0).uniform(-1.0, 1.0, (2, WIDTH)).astype(np.float32)
    model = products(weight, shared_input=False)
    exact = run(model, x)[0]

    fp8.add_qdq(model, {"x": float(np.max(np.abs(x)))})

    # E4M3 keeps 3 mantissa bits: each operand within 1/16 of itself.
    bound = (2 * 1 / 16 + 1 / 256) * np.abs(x) @ np.abs(weight)
    assert np.all(np.abs(run(model, x)[0] - exact) <= bound)
