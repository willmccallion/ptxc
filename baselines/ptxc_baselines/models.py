"""The target models (MLP, ResNet-50, BERT-base, GPT-2, Qwen3), exported to ONNX
with named `batch` and `sequence` dims that ptxc binds at import (D3)."""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.export import Dim

#: The opset every export uses, the newest the ONNX pin (D31) defines fully.
OPSET = 21

#: Hugging Face repositories and the revisions their weights are pinned to.
BERT = ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594")
GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
#: BERT-base fine-tuned on GLUE's SST-2, whose sentiment accuracy M8's
#: int8 models are scored by (D156).
BERT_SST2 = ("textattack/bert-base-uncased-SST-2", "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2")

#: Qwen3-0.6B, whose text generation M9 is measured on (D158).
QWEN3 = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")

#: The element types a model is exported in, by the name `export` takes.
DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}

#: The example sizes the exporter traces with; the dims stay symbolic. Both
#: are above 1, which torch.export would specialise the dim to.
EXAMPLE_BATCH = 2
EXAMPLE_SEQUENCE = 16


@dataclass(frozen=True)
class Export:
    """What to export: a module, example inputs and the names of things."""

    module: torch.nn.Module
    inputs: tuple[torch.Tensor, ...]
    input_names: list[str]
    output_names: list[str]
    #: For each input, the axes that are symbolic, by name.
    dims: list[dict[int, str]]
    #: Whether the exporter's optimiser runs, which among other things
    #: folds each batch normalisation into the convolution before it.
    optimize: bool = True


class Mlp(torch.nn.Module):
    """A three-layer MLP on flattened 28x28 images, with seeded weights."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(784, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class HiddenStates(torch.nn.Module):
    """BERT's final hidden states and pooled output, as a tuple."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )
        return out.last_hidden_state, out.pooler_output


class SentenceLogits(torch.nn.Module):
    """A BERT classifier's logits for each sentence."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )
        return out.logits


class Logits(torch.nn.Module):
    """A language model's next-token logits, without a key-value cache."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits


def mlp() -> Export:
    return Export(
        Mlp().eval(), (torch.randn(EXAMPLE_BATCH, 784),), ["x"], ["logits"], [{0: "batch"}]
    )


def resnet50() -> Export:
    from torchvision.models import ResNet50_Weights
    from torchvision.models import resnet50 as build

    module = build(weights=ResNet50_Weights.IMAGENET1K_V1).eval()
    image = torch.randn(EXAMPLE_BATCH, 3, 224, 224)
    return Export(module, (image,), ["image"], ["logits"], [{0: "batch"}])


def resnet50_unfolded() -> Export:
    """ResNet-50 with its batch normalisations kept, for ptxc to fold."""
    return dataclasses.replace(resnet50(), optimize=False)


def tokens() -> torch.Tensor:
    return torch.randint(0, 1000, (EXAMPLE_BATCH, EXAMPLE_SEQUENCE))


def bert_base() -> Export:
    from transformers import BertModel

    name, revision = BERT
    model = BertModel.from_pretrained(name, revision=revision, attn_implementation="eager").eval()
    ids = tokens()
    inputs = (ids, torch.ones_like(ids), torch.zeros_like(ids))
    sequence = {0: "batch", 1: "sequence"}
    names = ["input_ids", "attention_mask", "token_type_ids"]
    return Export(
        HiddenStates(model).eval(),
        inputs,
        names,
        ["last_hidden_state", "pooler_output"],
        [sequence] * 3,
    )


def bert_sst2() -> Export:
    from transformers import BertForSequenceClassification

    name, revision = BERT_SST2
    model = BertForSequenceClassification.from_pretrained(
        name, revision=revision, attn_implementation="eager"
    ).eval()
    ids = tokens()
    inputs = (ids, torch.ones_like(ids), torch.zeros_like(ids))
    names = ["input_ids", "attention_mask", "token_type_ids"]
    sequence = {0: "batch", 1: "sequence"}
    return Export(SentenceLogits(model).eval(), inputs, names, ["logits"], [sequence] * 3)


def gpt2() -> Export:
    from transformers import GPT2LMHeadModel

    name, revision = GPT2
    model = GPT2LMHeadModel.from_pretrained(
        name, revision=revision, attn_implementation="eager"
    ).eval()
    return Export(
        Logits(model).eval(), (tokens(),), ["input_ids"], ["logits"], [{0: "batch", 1: "sequence"}]
    )


def qwen3() -> Export:
    from transformers import Qwen3ForCausalLM

    name, revision = QWEN3
    # The weights are bf16's; f32 holds them exactly.
    model = Qwen3ForCausalLM.from_pretrained(
        name, revision=revision, attn_implementation="eager", dtype=torch.float32
    ).eval()
    return Export(
        Logits(model).eval(), (tokens(),), ["input_ids"], ["logits"], [{0: "batch", 1: "sequence"}]
    )


#: Every target model, by the name `export` takes.
MODELS: dict[str, Callable[[], Export]] = {
    "mlp": mlp,
    "resnet50": resnet50,
    "resnet50-unfolded": resnet50_unfolded,
    "bert-base": bert_base,
    "bert-sst2": bert_sst2,
    "gpt2": gpt2,
    "qwen3": qwen3,
}


def in_dtype(spec: Export, dtype: str) -> Export:
    """`spec` with its parameters, buffers and float inputs in `dtype`, so
    the exported graph computes in it throughout, as `module.half()` does."""
    target = DTYPES[dtype]
    inputs = tuple(t.to(target) if t.is_floating_point() else t for t in spec.inputs)
    return dataclasses.replace(spec, module=spec.module.to(target), inputs=inputs)


def dtype_suffixed(name: str, dtype: str) -> str:
    """`name` for a model or input set in `dtype`: as it is in f32, suffixed
    with the dtype otherwise, such as `resnet50-f16`."""
    return name if dtype == "f32" else f"{name}-{dtype}"


def target_of(name: str) -> tuple[str, str] | None:
    """The target model and dtype an exported model's `name` stands for."""
    for dtype in DTYPES:
        model = name.removesuffix(f"-{dtype}")
        if model in MODELS and dtype_suffixed(model, dtype) == name:
            return model, dtype
    return None


def exported(name: str) -> Export:
    """What the exported model `name` was exported from, such as ResNet-50
    in f16 for `resnet50-f16`."""
    target = target_of(name)
    if target is None:
        raise ValueError(f"{name!r} names no target model in any of {sorted(DTYPES)}")
    model, dtype = target
    return in_dtype(MODELS[model](), dtype)


def export(spec: Export, path: Path) -> None:
    """Exports `spec` to `path`, one self-contained ONNX file unless its
    weights pass protobuf's 2 GB, which go to `<path>.data` beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    named = {name: Dim(name) for axes in spec.dims for name in axes.values()}
    # A tuple in input order: a dict would have to use forward's argument names.
    dynamic = tuple({axis: named[dim] for axis, dim in axes.items()} for axes in spec.dims)
    with torch.no_grad():
        program = torch.onnx.export(
            spec.module,
            spec.inputs,
            dynamo=True,
            opset_version=OPSET,
            input_names=spec.input_names,
            output_names=spec.output_names,
            dynamic_shapes=dynamic,
            optimize=spec.optimize,
        )
    program.save(str(path), external_data=False)
