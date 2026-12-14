"""The whole-model suite's cases, inputs and checks, without a GPU."""

import weakref

import numpy as np
import torch

from ptxc_baselines import bench_models, models


def test_every_model_is_timed_in_each_type_at_each_batch_and_length_as_ptxc_bench_orders_them():
    ids = [case.id for case in bench_models.cases()]

    assert len(ids) == 42
    assert ids[0] == "models/mlp/f32/b1"
    assert ids[3] == "models/mlp/f16/b1"
    assert "models/bert-base/f16/b32/s128" in ids
    assert "models/resnet50/int8/b64" in ids
    assert ids[-2:] == ["models/gpt2/f16/b8/s128", "models/gpt2/f16/b8/s512"]


def test_a_case_records_its_sequence_only_for_a_model_of_sequences():
    mlp, *_, gpt2 = bench_models.cases()

    assert mlp.params() == {"model": "mlp", "dtype": "f32", "batch": 1}
    assert gpt2.params() == {"model": "gpt2", "dtype": "f16", "batch": 8, "sequence": 512}


def test_the_pattern_steps_through_minus_one_to_one_as_ptxc_bench_s_does():
    values = bench_models.pattern(201)

    assert values.dtype == np.float32
    assert ((values >= -1) & (values < 1)).all()
    np.testing.assert_allclose(values[:3], [-1.0, -0.63, -0.26], atol=1e-6)
    assert values[200] == values[0]


def fake_spec(*inputs: torch.Tensor, dims: list[dict[int, str]]) -> models.Export:
    return models.Export(torch.nn.Identity(), inputs, ["x"] * len(inputs), ["y"], dims)


def test_float_inputs_are_the_pattern_at_the_case_s_sizes_in_its_type():
    spec = fake_spec(torch.zeros(2, 3, 4, 4), dims=[{0: "batch"}])
    case = bench_models.ModelCase("resnet50", "f16", 8, None)

    (image,) = bench_models.case_inputs(case, spec)

    assert (image.shape, image.dtype) == ((8, 3, 4, 4), np.float16)
    assert image.flat[1] == np.float16(-0.63)


def test_integer_inputs_are_filled_as_the_definition_describes_each():
    tokens = torch.zeros(2, 16, dtype=torch.int64)
    spec = models.Export(
        torch.nn.Identity(),
        (tokens, tokens, tokens),
        ["input_ids", "attention_mask", "token_type_ids"],
        ["y"],
        [{0: "batch", 1: "sequence"}] * 3,
    )
    fills = {"input_ids": {"tokens": 30522}, "attention_mask": "ones", "token_type_ids": "zeros"}
    case = bench_models.ModelCase("bert-base", "f32", 2, 4, fills)

    ids, mask, types = bench_models.case_inputs(case, spec)

    assert [a.shape for a in (ids, mask, types)] == [(2, 4)] * 3
    assert ids.flat[:4].tolist() == [0, 7919, 15838, 23757]
    assert ((ids >= 0) & (ids < 30522)).all()
    assert mask.all() and not types.any()


def test_outputs_are_within_the_type_s_tolerance_widened_for_the_longest_reduction():
    case = bench_models.ModelCase("bert-base", "f16", 1, 128)
    expected = np.array([10.0, -2.0])
    widened = 1e-2 * 3072**0.5

    near = expected * (1 + 0.9 * widened)
    far = expected * (1 + 1.5 * widened)

    assert bench_models.within_tolerance(near, expected, case)
    assert not bench_models.within_tolerance(far, expected, case)


def test_a_baseline_s_mismatch_names_its_first_output_outside_the_tolerance():
    case = bench_models.ModelCase("bert-base", "f16", 1, 128)
    expected = [np.array([10.0, -2.0]), np.array([1.0])]

    assert bench_models.mismatch(expected, expected, case) is None
    assert bench_models.mismatch([expected[0], np.array([3.0])], expected, case) == (
        "output 1 is 2.0 from PyTorch's"
    )


def test_onnx_runtime_replays_cuda_graphs_on_pytorch_s_stream_without_tf32():
    options = bench_models.ort_provider(123456)

    assert options["enable_cuda_graph"] == "1"
    assert options["user_compute_stream"] == "123456"
    assert options["use_tf32"] == "0"


def test_pytorch_is_timed_accumulating_in_f32_with_cudnn_free_to_pick_its_fastest():
    bench_models.configure_for_timing()

    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    assert not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    assert torch.backends.cudnn.benchmark
    assert not torch.backends.cudnn.deterministic


class Launch:
    """A baseline's launch, whose release a weak reference sees."""

    def __call__(self):
        pass


def test_each_baseline_is_released_before_the_next_is_built(monkeypatch):
    built = []
    live_at_build = []

    def baseline(*_):
        live_at_build.append([launch() is not None for launch in built])
        launch = Launch()
        built.append(weakref.ref(launch))
        return launch, [np.zeros(2, dtype=np.float32)]

    for runner in ("torch_run", "compiled_run", "ort_run", "tensorrt_run"):
        monkeypatch.setattr(bench_models, runner, baseline)
    monkeypatch.setattr(bench_models, "timed", lambda case, launch: {"id": case.id})
    monkeypatch.setattr(bench_models, "configure_for_timing", lambda: None)
    monkeypatch.setattr(bench_models, "case_inputs", lambda case, spec: [])
    monkeypatch.setattr(models, "in_dtype", lambda spec, dtype: spec)
    case = bench_models.cases()[0]

    entries, problems = bench_models.run_case(case)

    assert sorted(entries) == ["ort", "pytorch", "tensorrt", "torch-compile"]
    assert problems == []
    assert live_at_build == [[], [False], [False, False], [False, False, False]]
