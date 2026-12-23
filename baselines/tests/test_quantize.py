"""Quantizing models to QDQ with ONNX Runtime."""

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from ptxc_baselines import quantize


def product_model(path: Path) -> None:
    """`y = x @ w` for `x: f32[batch, 8]` and a constant `w: f32[8, 4]`."""
    weight = numpy_helper.from_array(
        np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(8, 4), "w"
    )
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "product",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])],
        [weight],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)]), path)


def batches() -> list[list[np.ndarray]]:
    rng = np.random.default_rng(0)
    return [[rng.standard_normal((2, 8), dtype=np.float32)] for _ in range(3)]


def test_int8_quantizes_the_product_to_qdq(tmp_path):
    source, out = tmp_path / "model.onnx", tmp_path / "int8" / "model.onnx"
    product_model(source)

    quantize.quantize_int8(source, out, batches())

    ops = Counter(node.op_type for node in onnx.load(str(out)).graph.node)
    assert ops["MatMul"] == 1
    assert ops["QuantizeLinear"] >= 1 and ops["DequantizeLinear"] >= 2, ops
    assert not list(out.parent.glob("*prepared*"))


def conv_model(path: Path) -> None:
    """Two 1 by 1 convolutions with biases, the first of the input `x`,
    with a ReLU between them."""
    rng = np.random.default_rng(0)
    initializers = [
        numpy_helper.from_array(rng.standard_normal(shape, dtype=np.float32), name)
        for name, shape in [("w1", (4, 3, 1, 1)), ("b1", (4,)), ("w2", (2, 4, 1, 1)), ("b2", (2,))]
    ]
    nodes = [
        helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], name="stem"),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu"),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["y"], name="body"),
    ]
    graph = helper.make_graph(
        nodes,
        "convs",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 2, 4, 4])],
        initializers,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)]), path)


def conv_batches() -> list[list[np.ndarray]]:
    rng = np.random.default_rng(0)
    return [[rng.standard_normal((2, 3, 4, 4), dtype=np.float32)] for _ in range(3)]


def quantized_conv_model(tmp_path: Path) -> onnx.GraphProto:
    source, out = tmp_path / "model.onnx", tmp_path / "int8" / "model.onnx"
    conv_model(source)
    quantize.quantize_int8(source, out, conv_batches())
    return onnx.load(str(out)).graph


def test_int8_zero_points_are_all_zero_as_tensorrt_requires(tmp_path):
    graph = quantized_conv_model(tmp_path)

    initializers = {tensor.name: tensor for tensor in graph.initializer}
    zero_points = [
        numpy_helper.to_array(initializers[node.input[2]])
        for node in graph.node
        if node.op_type in ("QuantizeLinear", "DequantizeLinear")
    ]
    assert zero_points
    assert all(not point.any() for point in zero_points)


def test_int8_keeps_biases_in_float_and_the_inputs_convolution_unquantized(tmp_path):
    graph = quantized_conv_model(tmp_path)

    convs = {node.name: node for node in graph.node if node.op_type == "Conv"}
    assert convs["stem"].input == ["x", "w1", "b1"]
    assert [convs["body"].input[2]] == ["b2"]
    dequantized = {node.output[0] for node in graph.node if node.op_type == "DequantizeLinear"}
    assert set(convs["body"].input[:2]) <= dequantized
    assert all(tensor.data_type != TensorProto.INT32 for tensor in graph.initializer)


def test_fp8_quantizes_the_product_to_qdq(tmp_path):
    source, out = tmp_path / "model.onnx", tmp_path / "fp8" / "model.onnx"
    product_model(source)

    quantize.quantize_fp8(source, out, batches())

    ops = Counter(node.op_type for node in onnx.load(str(out)).graph.node)
    assert ops == Counter(MatMul=1, QuantizeLinear=1, DequantizeLinear=2)
    assert not list(out.parent.glob("*prepared*"))


def test_quantized_names_are_the_model_suffixed_with_the_type():
    assert quantize.quantized_name("resnet50", "int8") == "resnet50-int8"
    assert quantize.is_quantized("bert-base-fp8")
    assert not quantize.is_quantized("bert-base-f16")
    assert not quantize.is_quantized("gpt2-int8")


def test_int8_calibrated_otherwise_than_min_max_is_suffixed_with_the_method():
    assert quantize.quantized_name("resnet50", "int8", "percentile") == "resnet50-int8-percentile"
    assert quantize.is_quantized("bert-base-int8-percentile")
    assert not quantize.is_quantized("resnet50-fp8-percentile")


def test_fp8_has_no_other_calibration():
    try:
        quantize.quantize("resnet50", "fp8", "percentile")
    except ValueError as error:
        assert "D122" in str(error)
    else:
        raise AssertionError("FP8 accepted another calibration")


def test_percentile_clips_an_outlier_min_max_keeps(tmp_path):
    source = tmp_path / "model.onnx"
    product_model(source)
    rng = np.random.default_rng(0)
    data = rng.standard_normal((20_000, 8), dtype=np.float32)
    data[0, 0] = 100.0
    scales = {}
    for name, method in quantize.METHODS.items():
        out = tmp_path / name / "model.onnx"
        quantize.quantize_int8(source, out, [[data]], method)
        initializers = {
            t.name: numpy_helper.to_array(t) for t in onnx.load(str(out)).graph.initializer
        }
        scales[name] = float(initializers["x_scale"])

    assert scales["min-max"] == np.float32(100.0 / 127.0)
    assert scales["percentile"] < scales["min-max"] / 10
    assert scales["entropy"] < scales["min-max"] / 10


def test_entropy_leaves_no_augmented_model_behind(tmp_path):
    source, out = tmp_path / "model.onnx", tmp_path / "entropy" / "model.onnx"
    product_model(source)

    quantize.quantize_int8(source, out, batches(), quantize.METHODS["entropy"])

    assert sorted(path.name for path in out.parent.iterdir()) == ["model.onnx"]


def test_bert_calibrates_on_batches_of_its_three_inputs_from_its_own_seed():
    batches = quantize.calibration_batches("bert-base")

    assert len(batches) == quantize.CALIBRATION_SEQUENCES // quantize.CALIBRATION_BATCH
    assert [tensor.shape for tensor in batches[0]] == [(8, 128)] * 3
    first_checked = quantize.inputs.random_inputs("bert-base", 1, 128, 0)[0]
    assert not np.array_equal(batches[0][0][:1], first_checked)


def test_feeds_name_each_batch_by_the_models_inputs(tmp_path):
    source = tmp_path / "model.onnx"
    product_model(source)

    fed = list(quantize.feeds(source, batches()))

    assert [list(feed) for feed in fed] == [["x"]] * 3


def test_another_calibration_set_is_suffixed_and_recognised():
    assert (
        quantize.quantized_name("bert-sst2", "int8", "entropy", 3) == "bert-sst2-int8-entropy-set3"
    )
    assert quantize.is_quantized("resnet50-int8-set4")
    assert not quantize.is_quantized("resnet50-int8-set5")


def test_bert_base_has_one_calibration_set():
    with pytest.raises(ValueError, match="one set"):
        quantize.calibration_batches("bert-base", 1)
