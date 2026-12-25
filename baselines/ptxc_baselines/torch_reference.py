"""PyTorch's reference outputs: the module a target model was exported from,
run on the GPU on an input set, cached beside ONNX Runtime's as
`torch-<version>/` under the exported file's key (TESTING.md). For GPT-2's
perplexity, each next token's log-probability is cached instead, as
`log-probs-torch-<version>/` (D123), and for Qwen3's conversations, the reply
it writes greedily, as `greedy-torch-<version>/`."""

from collections.abc import Callable
from pathlib import Path

import ml_dtypes
import numpy as np
import torch

from . import models
from .inputs import read_set
from .paths import model_path
from .reference import provenance, tool_dir, write_manifest, write_outputs

#: The most tokens of a greedy reply.
REPLY = 64


def accumulate_in_f32() -> None:
    """Sets PyTorch's GPU products to accumulate in f32 everywhere, without
    TF32, as BENCHMARKING.md's fairness rules define f16 and f32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def configure_numerics() -> dict:
    """Sets PyTorch's GPU numerics for a reference: f32 accumulation and
    deterministic cuDNN algorithms. Returns the settings, for the manifest."""
    accumulate_in_f32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "allow_tf32": False,
        "allow_fp16_reduced_precision_reduction": False,
        "allow_bf16_reduced_precision_reduction": False,
        "cudnn_deterministic": True,
    }


def run_module(module: torch.nn.Module, tensors: list[np.ndarray], device: str) -> list[np.ndarray]:
    """`module`'s outputs on `tensors`, its positional inputs, computed on
    `device`: one array per output, as the exported graph's outputs are."""
    module = module.to(device)
    # A copy: arrays read from `.pb` files are read-only, which torch does not support.
    arguments = [torch.from_numpy(np.array(tensor)).to(device) for tensor in tensors]
    with torch.no_grad():
        outputs = module(*arguments)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    return [host_array(output) for output in outputs]


def host_array(tensor: torch.Tensor) -> np.ndarray:
    """`tensor` as an array in its own type, bf16 too, which `numpy()`
    refuses."""
    host = tensor.cpu()
    if host.dtype == torch.bfloat16:
        return host.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return host.numpy()


def log_probs(module: torch.nn.Module, windows: np.ndarray, device: str) -> np.ndarray:
    """The log-probability `module`, a language model's logits, gives each
    window's every next token: `[windows, window - 1]`, computed in f64 and
    rounded to f32, which ptxc's tensors hold. Windows run one at a time,
    so only one window's f64 log-softmax is ever held."""
    module = module.to(device)
    rows = []
    with torch.no_grad():
        for window in torch.from_numpy(np.array(windows)).to(device):
            logits = module(window[None])[0, :-1].double()
            chosen = torch.log_softmax(logits, dim=-1).gather(-1, window[1:, None])
            rows.append(chosen[:, 0].float().cpu().numpy())
    return np.stack(rows)


def greedy(
    module: torch.nn.Module, prompt: np.ndarray, ends: list[int], device: str
) -> list[np.ndarray]:
    """The reply `module`, a language model's logits, writes after `prompt`,
    `[1, tokens]`, taking the likeliest token each time, up to one of `ends`
    or `REPLY` tokens; and the logits each was taken by, `[reply, vocabulary]`.
    Everything is read again for each token, so no cache is trusted."""
    module = module.to(device)
    tokens = torch.from_numpy(np.array(prompt)).to(device)
    taken_by = []
    with torch.no_grad():
        while len(taken_by) < REPLY and not (taken_by and int(tokens[0, -1]) in ends):
            logits = module(tokens)[0, -1]
            taken_by.append(logits)
            tokens = torch.cat([tokens, logits.argmax().reshape(1, 1)], dim=1)
    return [host_array(tokens[0, prompt.shape[1] :]), host_array(torch.stack(taken_by))]


#: What a reference computes from the exported module and the set's
#: tensors: its outputs, and their names.
Compute = Callable[[models.Export, list[np.ndarray]], tuple[list[np.ndarray], list[str]]]


def cache(name: str, inputs: Path) -> Path:
    """Computes and caches PyTorch's outputs for the exported model `name`,
    such as `resnet50-f16`, on the input set in `inputs`, on GPU 0."""

    def outputs(spec: models.Export, tensors: list[np.ndarray]):
        return run_module(spec.module, tensors, "cuda"), spec.output_names

    return cache_computed(name, inputs, "torch-", outputs)


def cache_log_probs(name: str, inputs: Path) -> Path:
    """Computes and caches the log-probability the exported language model
    `name`, such as `gpt2-f16`, gives each next token of the windows in
    `inputs`, on GPU 0."""

    def outputs(spec: models.Export, tensors: list[np.ndarray]):
        return [log_probs(spec.module, tensors[0], "cuda")], ["log_probs"]

    return cache_computed(name, inputs, "log-probs-torch-", outputs)


def cache_greedy(name: str, inputs: Path) -> Path:
    """Computes and caches the greedy reply of the exported language model
    `name`, such as `qwen3-bf16`, to the conversation in `inputs`, on GPU 0."""

    def outputs(spec: models.Export, tensors: list[np.ndarray]):
        ends = spec.module.model.generation_config.eos_token_id
        return greedy(spec.module, tensors[0], ends, "cuda"), ["tokens", "logits"]

    return cache_computed(name, inputs, "greedy-torch-", outputs)


def cache_computed(name: str, inputs: Path, prefix: str, compute: Compute) -> Path:
    """Caches what `compute` makes of the exported model `name`'s module on
    the input set in `inputs`, as `<prefix><PyTorch's version>/`."""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch's references run on the GPU, and PyTorch sees none")
    model = model_path(name)
    if not model.is_file():
        raise FileNotFoundError(f"{model} does not exist: export {name} first")
    spec = models.exported(name)
    numerics = configure_numerics()
    out = tool_dir(model, inputs, f"{prefix}{torch.__version__}")
    outputs, output_names = compute(spec, read_set(inputs))
    write_outputs(out, outputs)
    tool = {
        "tool": "pytorch",
        "version": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "module": name,
        "numerics": numerics,
    }
    write_manifest(out, tool | provenance(model, inputs, output_names))
    return out
