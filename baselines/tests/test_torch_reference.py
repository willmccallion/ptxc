"""PyTorch references: running the module, the cache layout and manifest."""

import json

import ml_dtypes
import numpy as np
import onnx
import pytest
import torch
from onnx import numpy_helper

from ptxc_baselines import inputs, reference, torch_reference


class Pair(torch.nn.Module):
    """Two outputs from two inputs, as BERT's export has."""

    def forward(self, x, y):
        return x + 1, (x * y).sum(dim=1)


def test_every_output_comes_back_in_order_on_the_host():
    x = np.arange(6, dtype=np.float16).reshape(2, 3)
    y = np.full((2, 3), 2, dtype=np.float16)

    outputs = torch_reference.run_module(Pair(), [x, y], "cpu")

    assert [output.dtype for output in outputs] == [np.float16, np.float16]
    np.testing.assert_array_equal(outputs[0], x + 1)
    np.testing.assert_array_equal(outputs[1], [6, 24])


def test_a_module_with_one_output_gives_a_list_of_one():
    outputs = torch_reference.run_module(torch.nn.ReLU(), [np.array([-1.0, 2.0])], "cpu")

    assert len(outputs) == 1
    np.testing.assert_array_equal(outputs[0], [0.0, 2.0])


def test_a_bf16_output_keeps_its_type_and_bits():
    module = torch.nn.ReLU().to(torch.bfloat16)
    values = np.array([-1.0, 0.333, 70000.0], dtype=ml_dtypes.bfloat16)

    host = torch_reference.host_array(module(torch.tensor([-1.0, 0.333, 70000.0]).bfloat16()))

    assert host.dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(host[1:], values[1:])


class Bigram(torch.nn.Module):
    """Logits that favour the token after each one, over a vocabulary of 3."""

    def forward(self, ids):
        return torch.nn.functional.one_hot((ids + 1) % 3, 3).to(torch.float16) * 2


def test_each_next_token_s_log_probability_comes_back_in_f32():
    windows = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int64)

    chosen = torch_reference.log_probs(Bigram(), windows, "cpu")

    favoured, other = 2 - np.log(np.exp(2) + 2), -np.log(np.exp(2) + 2)
    assert (chosen.shape, chosen.dtype) == ((2, 2), np.float32)
    np.testing.assert_allclose(chosen, [[favoured, favoured], [other, other]], rtol=1e-7)


def test_a_greedy_reply_takes_the_likeliest_token_each_time_up_to_an_end():
    prompt = np.array([[2, 0]], dtype=np.int64)

    tokens, logits = torch_reference.greedy(Bigram(), prompt, [0], "cpu")

    np.testing.assert_array_equal(tokens, [1, 2, 0])
    np.testing.assert_array_equal(logits, [[0, 2, 0], [0, 0, 2], [2, 0, 0]])


def test_a_greedy_reply_that_never_ends_is_cut():
    prompt = np.array([[2, 0]], dtype=np.int64)

    tokens, logits = torch_reference.greedy(Bigram(), prompt, [3], "cpu")

    assert (len(tokens), logits.shape) == (torch_reference.REPLY, (torch_reference.REPLY, 3))


def test_numerics_accumulate_in_f32_without_tf32_and_deterministically():
    settings = torch_reference.configure_numerics()

    assert not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    assert torch.backends.cudnn.deterministic
    assert settings["allow_fp16_reduced_precision_reduction"] is False


def test_a_model_that_was_never_exported_says_to_export_it(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch_reference, "model_path", lambda name: tmp_path / name / "model.onnx")

    with pytest.raises(FileNotFoundError, match="export mlp-f16 first"):
        torch_reference.cache("mlp-f16", tmp_path / "set")


def test_references_need_a_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="on the GPU"):
        torch_reference.cache("mlp", tmp_path)


def test_the_cache_sits_beside_onnx_runtime_s_with_its_numerics(tmp_path, monkeypatch):
    model = tmp_path / "mlp" / "model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"an exported model")
    set_id = inputs.write_set(tmp_path / "set", [np.zeros((4, 784), dtype=np.float32)], {})
    monkeypatch.setattr(reference, "REFERENCE", tmp_path / "reference")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "test GPU")
    monkeypatch.setattr(torch_reference, "model_path", lambda name: model)
    on_the_cpu = torch_reference.run_module
    monkeypatch.setattr(
        torch_reference, "run_module", lambda module, tensors, _: on_the_cpu(module, tensors, "cpu")
    )

    out = torch_reference.cache("mlp", tmp_path / "set")

    sha = reference.model_sha256(model)
    assert out == tmp_path / "reference" / sha / set_id / f"torch-{torch.__version__}"
    manifest = json.loads((out / reference.MANIFEST).read_text())
    assert (manifest["tool"], manifest["module"], manifest["gpu"]) == ("pytorch", "mlp", "test GPU")
    assert manifest["numerics"]["allow_tf32"] is False
    assert manifest["outputs"] == ["logits"]
    logits = numpy_helper.to_array(onnx.load_tensor(str(out / "output_0.pb")))
    assert (logits.shape, logits.dtype) == ((4, 10), np.float32)


def test_log_probabilities_are_cached_apart_from_the_outputs(tmp_path, monkeypatch):
    model = tmp_path / "gpt2" / "model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"an exported model")
    windows = np.array([[0, 1, 2]], dtype=np.int64)
    set_id = inputs.write_set(tmp_path / "set", [windows], {})
    monkeypatch.setattr(reference, "REFERENCE", tmp_path / "reference")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "test GPU")
    monkeypatch.setattr(torch_reference, "model_path", lambda name: model)
    monkeypatch.setattr(
        torch_reference.models,
        "exported",
        lambda name: torch_reference.models.Export(Bigram(), (), ["input_ids"], ["logits"], []),
    )
    on_the_cpu = torch_reference.log_probs
    monkeypatch.setattr(
        torch_reference, "log_probs", lambda module, ids, _: on_the_cpu(module, ids, "cpu")
    )

    out = torch_reference.cache_log_probs("gpt2", tmp_path / "set")

    sha = reference.model_sha256(model)
    assert out == tmp_path / "reference" / sha / set_id / f"log-probs-torch-{torch.__version__}"
    manifest = json.loads((out / reference.MANIFEST).read_text())
    assert manifest["outputs"] == ["log_probs"]
    chosen = numpy_helper.to_array(onnx.load_tensor(str(out / "output_0.pb")))
    assert (chosen.shape, chosen.dtype) == ((1, 2), np.float32)
