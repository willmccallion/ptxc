"""PyTorch's reference outputs: the module a target model was exported from,
run on the GPU on an input set, cached beside ONNX Runtime's as
`torch-<version>/` under the exported file's key (TESTING.md)."""

from pathlib import Path

import numpy as np
import torch

from . import models
from .inputs import read_set
from .paths import model_path
from .reference import provenance, tool_dir, write_manifest, write_outputs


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
    return [output.cpu().numpy() for output in outputs]


def cache(name: str, inputs: Path) -> Path:
    """Computes and caches PyTorch's outputs for the exported model `name`,
    such as `resnet50-f16`, on the input set in `inputs`, on GPU 0."""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch's references run on the GPU, and PyTorch sees none")
    model = model_path(name)
    if not model.is_file():
        raise FileNotFoundError(f"{model} does not exist: export {name} first")
    spec = models.exported(name)
    numerics = configure_numerics()
    out = tool_dir(model, inputs, f"torch-{torch.__version__}")
    write_outputs(out, run_module(spec.module, read_set(inputs), "cuda"))
    tool = {
        "tool": "pytorch",
        "version": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "module": name,
        "numerics": numerics,
    }
    write_manifest(out, tool | provenance(model, inputs, spec.output_names))
    return out
