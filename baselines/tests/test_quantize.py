"""Quantizing models to QDQ with ONNX Runtime."""

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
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
