"""QDQ models of the target models: the same files ptxc and TensorRT's
explicit quantization read (BENCHMARKING.md). int8 comes from ONNX
Runtime's static quantizer configured as TensorRT needs (D124), FP8 from
`fp8`'s max-scaled recipe (D122); both quantize only products and
calibrate their activations on data the accuracy checks never read."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    create_calibrator,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from . import fp8, inputs, paths, sst2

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


#: What TensorRT's explicit quantization needs of ORT's quantizer: zero
#: points of 0, as its int8 is symmetric, and float biases, as it refuses a
#: `DequantizeLinear` of int32 and rounds a float bias onto its products'
#: grid itself.
TENSORRT_OPTIONS = {"ActivationSymmetric": True, "QuantizeBias": False}

#: The quantized types, by the name a quantized model is suffixed with.
KINDS = ("int8", "fp8")

#: The target models with a calibration recipe.
QUANTIZABLE = ("resnet50", "bert-base", "bert-sst2")

#: ONNX Runtime's calibration methods for int8, by name; min-max is D124's
#: recipe, the others are M8's comparisons for ptxc's own (D153).
METHODS = {
    "min-max": CalibrationMethod.MinMax,
    "percentile": CalibrationMethod.Percentile,
    "entropy": CalibrationMethod.Entropy,
}

#: The bins ORT's entropy calibrator is given in place of `quantize_static`'s
#: 128 and 128, which leave one candidate, the whole range (D155): 2048 bins
#: and 128 levels a sign, as TensorRT's entropy calibration bins magnitudes.
ENTROPY_OPTIONS = {"num_bins": 4096, "num_quantized_bins": 256}

#: The method D124's int8 models are calibrated by.
DEFAULT_METHOD = "min-max"


def quantized_name(
    model: str, kind: str, method: str = DEFAULT_METHOD, calibration: int = 0
) -> str:
    """The quantized model's name, such as `resnet50-int8`, suffixed by an
    int8 model's method other than min-max, as `resnet50-int8-percentile`,
    and by a calibration set other than D120's, as `resnet50-int8-set2`."""
    name = f"{model}-{kind}"
    name = name if method == DEFAULT_METHOD else f"{name}-{method}"
    return inputs.set_suffixed(name, calibration)


def is_quantized(name: str) -> bool:
    """Whether `name` names a quantized model this module makes."""
    names = {quantized_name(model, kind) for model in QUANTIZABLE for kind in KINDS}
    names |= {
        quantized_name(model, "int8", method, calibration)
        for model in QUANTIZABLE
        for method in METHODS
        for calibration in range(inputs.CALIBRATION_SETS)
    }
    return name in names


def calibration_batches(model: str, calibration: int = 0) -> list[list[np.ndarray]]:
    """The calibration data for `model`, as batches of its graph inputs:
    calibration set `calibration` of ImageNetV2's images or SST-2's
    training sentences, or for BERT-base D120's random sequences."""
    if model == "bert-base" and calibration != 0:
        raise ValueError("BERT-base calibrates on one set of random sequences")
    if model == "resnet50":
        spread = inputs.imagenet_v2_names(
            paths.IMAGENET_V2, CALIBRATION_IMAGES * inputs.CALIBRATION_SETS
        )
        names = inputs.calibration_set(spread, calibration)
        images = inputs.imagenet_inputs(paths.IMAGENET_V2, names)
        return [[images[start : start + CALIBRATION_BATCH]] for start in batch_starts(len(images))]
    if model == "bert-base":
        tensors = inputs.random_inputs(model, CALIBRATION_SEQUENCES, SEQUENCE, CALIBRATION_SEED)
        return [
            [tensor[start : start + CALIBRATION_BATCH] for tensor in tensors]
            for start in batch_starts(CALIBRATION_SEQUENCES)
        ]
    if model == "bert-sst2":
        texts, _ = sst2.sentences(paths.SST2_TRAIN)
        chosen = sst2.calibration_choice(sst2.CALIBRATION_SENTENCES, len(texts), calibration)
        tensors = sst2.tokenized([texts[i] for i in chosen])
        return [
            [tensor[start : start + CALIBRATION_BATCH] for tensor in tensors]
            for start in batch_starts(sst2.CALIBRATION_SENTENCES)
        ]
    raise ValueError(f"no calibration recipe for {model!r}")


def batch_starts(count: int) -> range:
    return range(0, count, CALIBRATION_BATCH)


def feeds(model_path: Path, batches: list[list[np.ndarray]]) -> Iterator[dict[str, np.ndarray]]:
    """Each batch as a feed of the model's graph inputs, by name."""
    names = [graph_input.name for graph_input in onnx.load(str(model_path)).graph.input]
    for batch in batches:
        yield dict(zip(names, batch, strict=True))


def quantize(model: str, kind: str, method: str = DEFAULT_METHOD, calibration: int = 0) -> Path:
    """Quantizes the exported f32 `model` statically to `kind`, int8 by
    `method` on calibration set `calibration`, writing it beside the
    exports, and returns its path."""
    if kind == "fp8" and (method != DEFAULT_METHOD or calibration != 0):
        raise ValueError("FP8 models are scaled by their maxima on D120's data (D122)")
    out = paths.model_path(quantized_name(model, kind, method, calibration))
    source, batches = paths.model_path(model), calibration_batches(model, calibration)
    if kind == "fp8":
        quantize_fp8(source, out, batches)
    else:
        quantize_int8(source, out, batches, METHODS[method])
    return out


def quantize_fp8(source: Path, out: Path, batches: list[list[np.ndarray]]) -> None:
    """Quantizes the ONNX file `source` to `out` in FP8, each product's
    inputs scaled by their maxima, activations' calibrated on `batches`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    prepared = prepare(source, out)
    try:
        ranges = fp8.activation_ranges(prepared, calibration_reader(prepared, batches))
        model = onnx.load(str(prepared))
        fp8.add_qdq(model, ranges)
        onnx.save(model, str(out))
    finally:
        prepared.unlink(missing_ok=True)


def prepare(source: Path, out: Path) -> Path:
    """`source` through ORT's quantization preprocessing, beside `out`."""
    prepared = out.with_name(f"{out.stem}-prepared.onnx")
    # ORT's symbolic shape inference stops at BERT's dynamic dimensions;
    # ONNX's own inference, which the preprocessing also runs, suffices.
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    return prepared


def quantize_int8(
    source: Path,
    out: Path,
    batches: list[list[np.ndarray]],
    method: CalibrationMethod = CalibrationMethod.MinMax,
) -> None:
    """Quantizes the ONNX file `source` to `out` in int8 with ONNX Runtime's
    static quantizer (D124): the products' inputs, but for convolutions of
    a graph input, weights per output channel, activations symmetric and
    calibrated by `method` on `batches`, biases in float."""
    out.parent.mkdir(parents=True, exist_ok=True)
    prepared = prepare(source, out)
    try:
        options = dict(TENSORRT_OPTIONS)
        if method == CalibrationMethod.Entropy:
            options["TensorQuantOverrides"] = entropy_ranges(prepared, out, batches)
            method = CalibrationMethod.MinMax
        quantize_static(
            str(prepared),
            str(out),
            calibration_reader(prepared, batches),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=list(fp8.PRODUCTS),
            nodes_to_exclude=input_convolutions(prepared),
            calibrate_method=method,
            extra_options=options,
        )
    finally:
        prepared.unlink(missing_ok=True)


def entropy_ranges(model: Path, out: Path, batches: list[list[np.ndarray]]) -> dict:
    """Each product activation's range by ORT's entropy calibrator with
    `ENTROPY_OPTIONS`, as the overrides `quantize_static` reads, which take
    the place of its own calibration's."""
    augmented = out.with_name(f"{out.stem}-augmented.onnx")
    try:
        calibrator = create_calibrator(
            model,
            list(fp8.PRODUCTS),
            augmented_model_path=augmented,
            calibrate_method=CalibrationMethod.Entropy,
            extra_options=ENTROPY_OPTIONS,
        )
        calibrator.collect_data(calibration_reader(model, batches))
        ranges = calibrator.compute_data()
    finally:
        augmented.unlink(missing_ok=True)
    return {
        name: [{"rmin": np.float32(data.range_value[0]), "rmax": np.float32(data.range_value[1])}]
        for name, data in ranges.items()
    }


def input_convolutions(model: Path) -> list[str]:
    """The convolutions of a graph input of the ONNX file `model`, such as
    ResNet-50's stem, which stay in float: TensorRT 11 has no int8 kernel
    for a stem of three channels fused with its ReLU and max pool."""
    graph = onnx.load(str(model)).graph
    graph_inputs = {graph_input.name for graph_input in graph.input}
    return [
        node.name for node in graph.node if node.op_type == "Conv" and node.input[0] in graph_inputs
    ]


def calibration_reader(model: Path, batches: list[list[np.ndarray]]) -> CalibrationDataReader:
    """ORT's reader of `batches`, each fed to `model`'s inputs."""

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.fed = feeds(model, batches)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self.fed, None)

    return Reader()
