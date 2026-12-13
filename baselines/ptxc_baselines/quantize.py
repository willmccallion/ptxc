"""QDQ models of the target models, from ONNX Runtime's static quantizer:
the same files ptxc and TensorRT's explicit quantization read
(BENCHMARKING.md). The exported f32 model is quantized in place of each
`QuantizeLinear`/`DequantizeLinear` pair ORT inserts, its activations
calibrated on data the accuracy checks never read."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx

from . import inputs, paths

#: The images ResNet-50 is calibrated on: evenly spaced ImageNetV2 images,
#: none of the ImageNet validation images its top-1 is measured on (D25).
CALIBRATION_IMAGES = 64

#: The random sequences BERT-base is calibrated on, from a seed no input
#: set it is checked on uses.
CALIBRATION_SEQUENCES = 32
CALIBRATION_SEED = 1

#: The calibration data's batch, and BERT's sequence length.
CALIBRATION_BATCH = 8
SEQUENCE = 128


#: The ops that multiply on tensor cores.
PRODUCTS = ("Conv", "MatMul", "Gemm")


@dataclass(frozen=True)
class Scheme:
    """How a quantized model's tensors are stored and calibrated."""

    #: ORT's `QuantType` name for activations and weights.
    quant_type: str
    #: ORT's `CalibrationMethod` name; FP8 takes `Distribution` only.
    calibration: str
    #: Weights' scales per output channel, as int8 allows and FP8 does not.
    per_channel: bool
    #: The ops whose inputs are quantized; `None` for ORT's default set.
    ops: tuple[str, ...] | None = None


#: Each quantized type, by the name a quantized model is suffixed with.
SCHEMES = {
    "int8": Scheme("QInt8", "MinMax", per_channel=True),
    # FP8 is a tensor-core type: only the products are quantized, and ORT's
    # distribution calibration has no statistics for the rest of BERT.
    "fp8": Scheme("QFLOAT8E4M3FN", "Distribution", per_channel=False, ops=PRODUCTS),
}

#: The target models with a calibration recipe.
QUANTIZABLE = ("resnet50", "bert-base")


def quantized_name(model: str, kind: str) -> str:
    """The quantized model's name, such as `resnet50-int8`."""
    return f"{model}-{kind}"


def is_quantized(name: str) -> bool:
    """Whether `name` names a quantized model this module makes."""
    return any(name == quantized_name(model, kind) for model in QUANTIZABLE for kind in SCHEMES)


def calibration_batches(model: str) -> list[list[np.ndarray]]:
    """The calibration data for `model`, as batches of its graph inputs."""
    if model == "resnet50":
        names = inputs.imagenet_v2_names(paths.IMAGENET_V2, CALIBRATION_IMAGES)
        images = inputs.imagenet_inputs(paths.IMAGENET_V2, names)
        return [[images[start : start + CALIBRATION_BATCH]] for start in batch_starts(len(images))]
    if model == "bert-base":
        tensors = inputs.random_inputs(model, CALIBRATION_SEQUENCES, SEQUENCE, CALIBRATION_SEED)
        return [
            [tensor[start : start + CALIBRATION_BATCH] for tensor in tensors]
            for start in batch_starts(CALIBRATION_SEQUENCES)
        ]
    raise ValueError(f"no calibration recipe for {model!r}")


def batch_starts(count: int) -> range:
    return range(0, count, CALIBRATION_BATCH)


def feeds(model_path: Path, batches: list[list[np.ndarray]]) -> Iterator[dict[str, np.ndarray]]:
    """Each batch as a feed of the model's graph inputs, by name."""
    names = [graph_input.name for graph_input in onnx.load(str(model_path)).graph.input]
    for batch in batches:
        yield dict(zip(names, batch, strict=True))


def quantize(model: str, kind: str) -> Path:
    """Quantizes the exported f32 `model` statically to `kind`, writing it
    beside the exports, and returns its path."""
    out = paths.model_path(quantized_name(model, kind))
    quantize_file(paths.model_path(model), out, SCHEMES[kind], calibration_batches(model))
    return out


def quantize_file(source: Path, out: Path, scheme: Scheme, batches: list[list[np.ndarray]]) -> None:
    """Quantizes the ONNX file `source` to `out` as `scheme` says, its
    activations calibrated on `batches` of its inputs."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out.parent.mkdir(parents=True, exist_ok=True)
    prepared = out.with_name(f"{out.stem}-prepared.onnx")
    # ORT's symbolic shape inference stops at BERT's dynamic dimensions;
    # ONNX's own inference, which the preprocessing also runs, suffices.
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.batches = feeds(prepared, batches)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self.batches, None)

    quant_type = QuantType[scheme.quant_type]
    try:
        quantize_static(
            str(prepared),
            str(out),
            Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=quant_type,
            weight_type=quant_type,
            per_channel=scheme.per_channel,
            calibrate_method=CalibrationMethod[scheme.calibration],
            op_types_to_quantize=list(scheme.ops) if scheme.ops else None,
        )
    finally:
        prepared.unlink(missing_ok=True)
