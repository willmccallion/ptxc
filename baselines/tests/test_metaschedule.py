"""MetaSchedule's setup that needs neither TVM nor a GPU: the CUDA root its
compiles read, and the static shapes its importer needs."""

import numpy as np
import onnx
from onnx import TensorProto, helper

from ptxc_baselines import metaschedule


def test_the_cuda_root_links_the_headers_where_tvm_looks_for_them(tmp_path):
    root = metaschedule.cuda_root(tmp_path)

    include = root / "include"
    per_target = root / "targets" / metaschedule.CUDA_TARGET / "include"
    assert include.is_symlink() and per_target.is_symlink()
    assert (include / "cuda_runtime.h").is_file()
    assert (per_target / "cccl" / "cuda" / "std" / "cstdint").is_file()
    assert metaschedule.cuda_root(tmp_path) == root


def test_an_input_s_symbolic_dimensions_take_the_case_s_sizes():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    shape = helper.make_tensor("shape", TensorProto.INT64, [2], [-1, 2])
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["x", "shape"], ["y"])], "g", [x], [y], [shape]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    fixed = metaschedule.static_shapes(model, [np.zeros((3, 4), dtype=np.float32)])

    dims = [dim.dim_value for dim in fixed.graph.input[0].type.tensor_type.shape.dim]
    output = [dim.dim_value for dim in fixed.graph.output[0].type.tensor_type.shape.dim]
    assert dims == [3, 4]
    assert output == [6, 2]
    onnx.checker.check_model(fixed)


def test_measured_trials_count_the_tuning_records(tmp_path):
    (tmp_path / "database_tuning_record.json").write_text('{"a": 1}\n{"b": 2}\n\n{"c": 3}\n')

    assert metaschedule.measured_trials(tmp_path) == 3
