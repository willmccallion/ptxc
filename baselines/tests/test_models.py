"""Exporting in a dtype, and the names exports go by."""

import pytest
import torch

from ptxc_baselines import models


def test_an_f32_export_keeps_the_model_s_name_and_others_are_suffixed():
    assert models.dtype_suffixed("resnet50", "f32") == "resnet50"
    assert models.dtype_suffixed("resnet50-unfolded", "f16") == "resnet50-unfolded-f16"


def test_an_exported_name_leads_back_to_its_model_and_dtype():
    assert models.target_of("bert-base") == ("bert-base", "f32")
    assert models.target_of("resnet50-unfolded-f16") == ("resnet50-unfolded", "f16")
    assert models.target_of("qwen3-bf16") == ("qwen3", "bf16")
    assert models.target_of("resnet50-f64") is None
    assert models.target_of("model.onnx") is None


def test_a_name_that_is_no_export_is_refused():
    with pytest.raises(ValueError, match="names no target model"):
        models.exported("vgg16-f16")


def test_converting_to_f16_converts_the_weights_and_float_inputs_only():
    ids = torch.tensor([[1, 2]])
    spec = models.Export(
        torch.nn.Linear(2, 3), (torch.ones(1, 2), ids), ["x", "ids"], ["y"], [{}, {}]
    )

    converted = models.in_dtype(spec, "f16")

    assert {p.dtype for p in converted.module.parameters()} == {torch.float16}
    assert [t.dtype for t in converted.inputs] == [torch.float16, torch.int64]
    assert torch.equal(converted.inputs[1], ids)


def test_the_exported_mlp_in_f16_is_the_seeded_mlp_halved():
    halved = models.exported("mlp-f16").module
    seeded = models.Mlp()

    for half, full in zip(halved.parameters(), seeded.parameters(), strict=True):
        assert half.dtype == torch.float16
        assert torch.equal(half, full.half())
