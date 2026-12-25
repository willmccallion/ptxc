//! The target models' accuracy checks: which export of each model runs on
//! which input set, whose outputs it must match there, and how closely
//! (TESTING.md).

use crate::compare::{OutputsMismatch, Tolerance, compare_outputs};
use crate::data::{DataError, Export, Precision, model};
use crate::reference::{ImageSource, InputSet, ReferenceError, Seed, Tool, inputs, reference};
use ptxc_core::{Dim, ElementCount, HostTensor};
use std::path::PathBuf;

/// A target model's export, the input set it is checked on, the tool whose
/// outputs it must match there, and its longest reduction, which widens the
/// tolerance by its square root.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ModelCheck {
    /// The export.
    pub export: Export,
    /// The input set.
    pub inputs: InputSet,
    /// The tool.
    pub tool: Tool,
    /// The most terms any of the model's sums adds.
    pub longest_reduction: ElementCount,
}

/// An input set and a tool's outputs on it.
#[derive(Clone, Debug)]
pub struct ReferenceRun {
    /// The input set's tensors, in input order.
    pub inputs: Vec<HostTensor>,
    /// The tool's outputs, in output order.
    pub outputs: Vec<HostTensor>,
}

impl ModelCheck {
    /// The export's ONNX file, which must exist.
    pub fn model(&self) -> Result<PathBuf, DataError> {
        model(self.export)
    }

    /// The input set, and the tool's cached outputs on it.
    pub fn reference_run(&self) -> Result<ReferenceRun, ReferenceError> {
        let model = self.model()?;
        let directory = self.inputs.directory()?;
        let outputs = reference(self.tool, &model, &directory)?;
        Ok(ReferenceRun { inputs: inputs(&directory)?, outputs })
    }

    /// Compares `actual`, the model's outputs on the input set, with
    /// `expected`, the tool's, each within the tolerance of its element type
    /// widened for the longest reduction.
    pub fn compare(
        &self,
        actual: &[HostTensor],
        expected: &[HostTensor],
    ) -> Result<(), OutputsMismatch> {
        compare_outputs(actual, expected, |dtype| {
            Tolerance::for_dtype(dtype).for_reduction(self.longest_reduction)
        })
    }
}

const SEQUENCE: Dim = Dim::new(128);

const fn random(model: &'static str, batch: u64) -> InputSet {
    InputSet::Random { model, batch: Dim::new(batch), sequence: SEQUENCE, seed: Seed::new(0) }
}

const fn f32_export(model: &'static str) -> Export {
    Export { model, precision: Precision::F32 }
}

const fn images(precision: Precision) -> InputSet {
    InputSet::Images { source: ImageSource::ImageNetV2, count: Dim::new(16), precision }
}

/// The three-layer MLP, against ONNX Runtime.
pub const MLP: ModelCheck = ModelCheck {
    export: f32_export("mlp"),
    inputs: random("mlp", 4),
    tool: Tool::OnnxRuntime,
    longest_reduction: ElementCount::new(784),
};

/// ResNet-50 on 16 ImageNetV2 images, against ONNX Runtime.
pub const RESNET50: ModelCheck = ModelCheck {
    export: f32_export("resnet50"),
    inputs: images(Precision::F32),
    tool: Tool::OnnxRuntime,
    longest_reduction: ElementCount::new(3 * 3 * 512),
};

/// ResNet-50 exported with its batch normalisations, which the standard
/// passes fold into its convolutions.
pub const RESNET50_UNFOLDED: ModelCheck =
    ModelCheck { export: f32_export("resnet50-unfolded"), ..RESNET50 };

const RESNET50_F16_EXPORT: Export = Export { model: "resnet50", precision: Precision::F16 };

/// ResNet-50 in f16 on the same images rounded to f16, against PyTorch
/// running the halved module on the GPU.
pub const RESNET50_F16: ModelCheck = ModelCheck {
    export: RESNET50_F16_EXPORT,
    inputs: images(Precision::F16),
    tool: Tool::PyTorch(RESNET50_F16_EXPORT),
    ..RESNET50
};

/// BERT-base on random token ids, against ONNX Runtime.
pub const BERT_BASE: ModelCheck = ModelCheck {
    export: f32_export("bert-base"),
    inputs: random("bert-base", 1),
    tool: Tool::OnnxRuntime,
    longest_reduction: ElementCount::new(3072),
};

/// BERT-base exported in `precision`, on a `batch` of the f32 model's
/// sequences, against PyTorch running the module it was exported from.
pub const fn bert_base_against_pytorch(precision: Precision, batch: Dim) -> ModelCheck {
    let export = Export { model: "bert-base", precision };
    ModelCheck {
        export,
        inputs: random("bert-base", batch.get()),
        tool: Tool::PyTorch(export),
        longest_reduction: BERT_BASE.longest_reduction,
    }
}

/// BERT-base in f16 on the f32 model's token ids, against PyTorch.
pub const BERT_BASE_F16: ModelCheck = bert_base_against_pytorch(Precision::F16, Dim::new(1));

/// GPT-2 on random token ids, against ONNX Runtime.
pub const GPT2: ModelCheck = ModelCheck {
    export: f32_export("gpt2"),
    inputs: random("gpt2", 1),
    tool: Tool::OnnxRuntime,
    longest_reduction: ElementCount::new(3072),
};

const GPT2_F16_EXPORT: Export = Export { model: "gpt2", precision: Precision::F16 };

/// GPT-2 in f16 on the f32 model's token ids, against PyTorch running the
/// halved module on the GPU: its attention fused, causal and on tensor
/// cores (D117, D118).
pub const GPT2_F16: ModelCheck =
    ModelCheck { export: GPT2_F16_EXPORT, tool: Tool::PyTorch(GPT2_F16_EXPORT), ..GPT2 };

/// Qwen3-0.6B on random token ids, against ONNX Runtime: RMS norms, rotary
/// embeddings and grouped-query attention, whole sequences at a time.
pub const QWEN3: ModelCheck = ModelCheck {
    export: f32_export("qwen3"),
    inputs: random("qwen3", 1),
    tool: Tool::OnnxRuntime,
    longest_reduction: ElementCount::new(3072),
};

const QWEN3_BF16_EXPORT: Export = Export { model: "qwen3", precision: Precision::Bf16 };

/// Qwen3-0.6B in bf16, the type it is published in, on the f32 model's
/// token ids, against PyTorch running the same module on the GPU.
pub const QWEN3_BF16: ModelCheck =
    ModelCheck { export: QWEN3_BF16_EXPORT, tool: Tool::PyTorch(QWEN3_BF16_EXPORT), ..QWEN3 };

/// `check`'s model quantized to `precision` from its f32 export, on the
/// same inputs, against ONNX Runtime running the same QDQ file.
pub const fn quantized(check: ModelCheck, precision: Precision) -> ModelCheck {
    let export = Export { model: check.export.model, precision };
    ModelCheck { export, tool: Tool::OnnxRuntime, ..check }
}

/// Qwen3-0.6B computing in f32 on int8 weights, against ONNX Runtime
/// running the same file.
pub const QWEN3_F32_INT8: ModelCheck = quantized(QWEN3, Precision::F32Int8);

/// Qwen3-0.6B computing in bf16 on int8 weights, which has no outside
/// reference: ONNX Runtime's CPU kernels dequantize no weights to bf16.
pub const QWEN3_BF16_INT8: Export = Export { model: "qwen3", precision: Precision::Bf16Int8 };

/// Qwen3-0.6B computing in bf16 on int4 weights, which has none either.
pub const QWEN3_BF16_INT4: Export = Export { model: "qwen3", precision: Precision::Bf16Int4 };

/// Qwen3-0.6B computing in bf16, but for the products of int8 weights by
/// int8 values. It has no reference either.
pub const QWEN3_BF16_SMOOTH_INT8: Export =
    Export { model: "qwen3", precision: Precision::Bf16SmoothInt8 };

/// ResNet-50 in int8 QDQ on 16 ImageNetV2 images.
pub const RESNET50_INT8: ModelCheck = quantized(RESNET50, Precision::Int8);

/// BERT-base in int8 QDQ on random token ids.
pub const BERT_BASE_INT8: ModelCheck = quantized(BERT_BASE, Precision::Int8);

/// ResNet-50 in FP8 E4M3 QDQ on 16 ImageNetV2 images.
pub const RESNET50_FP8: ModelCheck = quantized(RESNET50, Precision::Fp8);

/// BERT-base in FP8 E4M3 QDQ on random token ids.
pub const BERT_BASE_FP8: ModelCheck = quantized(BERT_BASE, Precision::Fp8);
