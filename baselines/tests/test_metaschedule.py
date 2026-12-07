"""MetaSchedule's setup that needs neither TVM nor a GPU: the CUDA root its
compiles read, and the static shapes its importer needs."""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from ptxc_baselines import bench_models, gpu, metaschedule
from ptxc_baselines.bench_models import ModelCase


def crt_directory(tmp_path):
    crt = tmp_path / "crt"
    crt.mkdir()
    (crt / "mma.h").write_text("")
    return crt


def test_the_cuda_root_links_the_headers_where_tvm_looks_for_them(tmp_path):
    crt = crt_directory(tmp_path)

    root = metaschedule.cuda_root(tmp_path / "work", crt)

    include = root / "include"
    per_target = root / "targets" / metaschedule.CUDA_TARGET / "include"
    assert include.is_symlink()
    assert (include / "cuda_runtime.h").is_file()
    assert (per_target / "cccl" / "cuda" / "std" / "cstdint").is_file()
    assert (per_target / "crt" / "mma.h").is_file()
    assert metaschedule.cuda_root(tmp_path / "work", crt) == root


def test_the_crt_headers_come_from_the_dev_shell(tmp_path, monkeypatch):
    crt = crt_directory(tmp_path)
    monkeypatch.setenv(metaschedule.CRT_VARIABLE, str(crt))

    assert metaschedule.crt_headers() == crt


@pytest.mark.parametrize("value", [None, "missing", "empty"])
def test_crt_headers_not_there_are_refused(tmp_path, monkeypatch, value):
    (tmp_path / "empty").mkdir()
    if value is None:
        monkeypatch.delenv(metaschedule.CRT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(metaschedule.CRT_VARIABLE, str(tmp_path / value))

    with pytest.raises(metaschedule.MissingHeaders, match="nix develop"):
        metaschedule.crt_headers()


def test_a_run_that_stops_keeps_the_cases_tuned_before_it(tmp_path, monkeypatch):
    import torch

    first, second = (ModelCase("resnet50", dtype, 1, None) for dtype in ["f32", "f16"])
    monkeypatch.setenv(metaschedule.CRT_VARIABLE, str(crt_directory(tmp_path)))
    monkeypatch.setattr(gpu, "ensure_idle", lambda: None)
    monkeypatch.setattr(gpu, "identity", lambda: ("GPU", "driver"))
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(bench_models, "cases", lambda: [first, second])

    def run_case(case, trials, work):
        if case is second:
            raise RuntimeError("compile failed")
        return {"id": case.id}

    monkeypatch.setattr(metaschedule, "run_case", run_case)

    with pytest.raises(RuntimeError, match="compile failed"):
        metaschedule.run(tmp_path / "out", None, 8)

    written = json.loads((tmp_path / "out" / "models-tvm-metaschedule.json").read_text())
    assert written["cases"] == [{"id": first.id}]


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


def test_tuning_seeds_metaschedule_s_search(tmp_path, monkeypatch):
    import tvm
    from tvm.relax.frontend.onnx import from_onnx
    from tvm.s_tir import meta_schedule

    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 8])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [8, 4])
    c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [4, 4])
    graph = helper.make_graph([helper.make_node("MatMul", ["a", "b"], ["c"])], "g", [a, b], [c])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    seeds = []

    def tune_relax(module, params, target, work_dir, max_trials_global, seed):
        seeds.append(seed)
        Path(work_dir).mkdir(parents=True)
        meta_schedule.database.JSONDatabase(work_dir=work_dir)

    monkeypatch.setattr(meta_schedule.relax_integration, "tune_relax", tune_relax)
    target = tvm.target.Target(metaschedule.TARGET)

    with target:
        tuned = metaschedule.seeded_tuning(from_onnx(model), target, 8, tmp_path / "logs")

    assert seeds == [metaschedule.SEED]
    assert "main" in [var.name_hint for var in tuned.get_global_vars()]
