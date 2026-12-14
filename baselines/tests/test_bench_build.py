"""TensorRT's build suite, without a GPU."""

from onnx import TensorProto, helper

from ptxc_baselines import bench_build, bench_models


def test_input_shapes_bind_the_named_dims_to_the_case_and_skip_initializers(tmp_path):
    path = tmp_path / "model.onnx"
    graph = helper.make_graph(
        [helper.make_node("Identity", ["ids"], ["y"])],
        "g",
        [
            helper.make_tensor_value_info("ids", TensorProto.INT64, ["batch", "sequence"]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.INT64, ["batch", "sequence"])],
        [helper.make_tensor("w", TensorProto.FLOAT, [3], [1.0, 2.0, 3.0])],
    )
    path.write_bytes(helper.make_model(graph).SerializeToString())
    case = bench_models.ModelCase("gpt2", "f16", 8, 512)

    assert bench_build.input_shapes(path, case) == {"ids": (8, 512)}


def test_each_case_is_built_at_the_default_level_and_the_timed_one():
    assert bench_build.LEVELS == (3, 5)
