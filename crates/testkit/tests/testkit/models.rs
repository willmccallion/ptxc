//! The target models' accuracy checks.

use ptxc_core::{Dim, ElementCount, HostTensor};
use ptxc_testkit::compare::OutputsMismatch;
use ptxc_testkit::data::{DataError, Export, Precision};
use ptxc_testkit::models::{
    BERT_BASE, BERT_BASE_F16, BERT_BASE_FP8, BERT_BASE_INT8, GPT2, GPT2_F16, MLP, ModelCheck,
    QWEN3, QWEN3_BF16, QWEN3_BF16_INT4, QWEN3_BF16_INT8, QWEN3_BF16_SMOOTH_INT8, QWEN3_F32_INT8,
    RESNET50, RESNET50_F16, RESNET50_FP8, RESNET50_INT8, RESNET50_UNFOLDED,
    bert_base_against_pytorch, quantized,
};
use ptxc_testkit::reference::{ReferenceError, Tool};

#[test]
fn f16_checks_read_pytorch_s_outputs_for_their_own_export() {
    for (f16, f32) in [(&RESNET50_F16, &RESNET50), (&BERT_BASE_F16, &BERT_BASE), (&GPT2_F16, &GPT2)]
    {
        assert_eq!(f16.export, Export { model: f32.export.model, precision: Precision::F16 });
        assert_eq!(f16.tool, Tool::PyTorch(f16.export));
        assert_eq!(f16.longest_reduction, f32.longest_reduction);
    }
}

#[test]
fn qwen3_in_bf16_reads_pytorch_s_outputs_on_the_f32_model_s_token_ids() {
    assert_eq!(QWEN3.tool, Tool::OnnxRuntime);
    assert_eq!(QWEN3_BF16.export, Export { model: "qwen3", precision: Precision::Bf16 });
    assert_eq!(QWEN3_BF16.tool, Tool::PyTorch(QWEN3_BF16.export));
    assert_eq!(QWEN3_BF16.inputs, QWEN3.inputs);
}

#[test]
fn quantized_checks_run_onnx_runtime_on_their_own_export_of_the_f32_model_s_inputs() {
    let checks = [
        (&RESNET50_INT8, &RESNET50, Precision::Int8),
        (&BERT_BASE_INT8, &BERT_BASE, Precision::Int8),
        (&RESNET50_FP8, &RESNET50, Precision::Fp8),
        (&BERT_BASE_FP8, &BERT_BASE, Precision::Fp8),
        (&QWEN3_F32_INT8, &QWEN3, Precision::F32Int8),
    ];
    let of_pytorch_s_f16_check = quantized(RESNET50_F16, Precision::Int8);

    assert_eq!(of_pytorch_s_f16_check.tool, Tool::OnnxRuntime);
    for (quantized, f32, precision) in checks {
        assert_eq!(quantized.export, Export { model: f32.export.model, precision });
        assert_eq!(quantized.tool, Tool::OnnxRuntime);
        assert_eq!(quantized.inputs, f32.inputs);
        assert_eq!(quantized.longest_reduction, f32.longest_reduction);
    }
}

#[test]
fn qwen3_s_quantized_weights_are_named_after_the_type_it_computes_in() {
    assert_eq!(QWEN3_F32_INT8.export.name(), "qwen3-f32-int8");
    assert_eq!(QWEN3_BF16_INT8.name(), "qwen3-bf16-int8");
    assert_eq!(QWEN3_BF16_INT4.name(), "qwen3-bf16-int4");
    assert_eq!(QWEN3_BF16_SMOOTH_INT8.name(), "qwen3-bf16-smooth-int8");
}

#[test]
fn resnet50_s_longest_reduction_is_a_3x3_convolution_over_512_channels() {
    assert_eq!(RESNET50.longest_reduction, ElementCount::new(4608));
}

#[test]
fn the_unfolded_resnet50_is_its_own_export_on_resnet50_s_images() {
    assert_eq!(RESNET50_UNFOLDED.export.name(), "resnet50-unfolded");
    assert_eq!(RESNET50_UNFOLDED.inputs, RESNET50.inputs);
}

#[test]
fn resnet50_in_f16_runs_on_the_f32_model_s_images_rounded_to_f16() {
    assert_eq!(RESNET50.inputs.name(), "imagenetv2-16");
    assert_eq!(RESNET50_F16.inputs.name(), "imagenetv2-16-f16");
}

#[test]
fn bert_base_in_f16_runs_on_the_f32_model_s_token_ids() {
    assert_eq!(BERT_BASE_F16.inputs, BERT_BASE.inputs);
}

#[test]
fn a_missing_export_fails_with_the_command_that_makes_it() {
    let check =
        ModelCheck { export: Export { model: "no-such-model", precision: Precision::F16 }, ..MLP };

    let error = check.reference_run();

    let Err(ReferenceError::Missing(DataError::NotFetched { fetch, .. })) = error else {
        panic!("{error:?}")
    };
    assert_eq!(fetch, check.export.command());
}

#[test]
fn outputs_are_held_to_their_type_s_tolerance_widened_by_the_longest_reduction() {
    let expected = [HostTensor::vector(vec![1.0_f32].into())];
    let actual = [HostTensor::vector(vec![1.0005_f32].into())];
    let check = |length| ModelCheck { longest_reduction: ElementCount::new(length), ..MLP };

    let unwidened = check(1).compare(&actual, &expected);
    let widened = check(100).compare(&actual, &expected);

    assert!(matches!(unwidened, Err(OutputsMismatch::Output { .. })), "{unwidened:?}");
    assert_eq!(widened, Ok(()));
}

#[test]
fn bert_base_against_pytorch_runs_a_batch_of_the_f32_model_s_sequences() {
    let check = bert_base_against_pytorch(Precision::F16, Dim::new(256));

    assert_eq!(check.inputs.name(), "bert-base-batch256-sequence128-seed0");
    assert_eq!(check.tool, Tool::PyTorch(check.export));
    assert_eq!(check.longest_reduction, BERT_BASE.longest_reduction);
    assert_eq!(bert_base_against_pytorch(Precision::F16, Dim::new(1)), BERT_BASE_F16);
}
