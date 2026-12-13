//! The f16 target models compiled from their exports and run on the GPU,
//! against PyTorch running the halved modules on the same inputs. The
//! models, input sets and references come from `baselines/`; a missing one
//! fails with the command that makes it.

use crate::device::{device, target};
use ptxc_compiler::Compilation;
use ptxc_core::Evaluate;
use ptxc_core::HostTensor;
use ptxc_runtime::{Executor, load};
use ptxc_testkit::models::{BERT_BASE_F16, GPT2_F16, ModelCheck, RESNET50_F16};
use ptxc_testkit::quantized::{
    BERT_BASE_FP8_ACCURACY, BERT_BASE_INT8_ACCURACY, QuantizedCheck, RESNET50_FP8_ACCURACY,
    RESNET50_INT8_ACCURACY,
};

/// Compiles `check`'s model, runs it on the eager executor, and compares
/// every output with its tool's.
fn matches_its_reference(check: &ModelCheck) {
    let path = check.model().unwrap_or_else(|error| panic!("{error}"));
    let run = check.reference_run().unwrap_or_else(|error| panic!("{error}"));
    let onnx = std::fs::read(&path).unwrap();
    let compilation = Compilation::import(&onnx, &check.inputs.import_options(), target()).unwrap();
    let program = compilation.optimize().unwrap().partition().unwrap().lower().unwrap();
    let program = program.schedule().unwrap().emit().unwrap();
    let mut executor = Executor::eager(load(program, device()).unwrap());

    let actual = executor.evaluate(&run.inputs).unwrap();

    if let Err(mismatch) = check.compare(&actual, &run.outputs) {
        panic!("{}: {mismatch}", check.export.name());
    }
}

#[test]
#[ignore = "needs the f16 ResNet-50 export, 16 f16 ImageNetV2 images and their PyTorch reference"]
fn resnet50_in_f16_matches_pytorch_on_16_images() {
    matches_its_reference(&RESNET50_F16);
}

#[test]
#[ignore = "needs the f16 BERT-base export, its input set and its PyTorch reference"]
fn bert_base_in_f16_matches_pytorch() {
    matches_its_reference(&BERT_BASE_F16);
}

#[test]
#[ignore = "needs the f16 GPT-2 export, its input set and its PyTorch reference"]
fn gpt2_in_f16_matches_pytorch() {
    matches_its_reference(&GPT2_F16);
}

/// Compiles `model` for `check`'s input set and runs it on the eager
/// executor.
fn compiled_outputs(check: &ModelCheck, inputs: &[HostTensor]) -> Vec<HostTensor> {
    let path = check.model().unwrap_or_else(|error| panic!("{error}"));
    let onnx = std::fs::read(&path).unwrap();
    let compilation = Compilation::import(&onnx, &check.inputs.import_options(), target()).unwrap();
    let program = compilation.optimize().unwrap().partition().unwrap().lower().unwrap();
    let program = program.schedule().unwrap().emit().unwrap();
    let mut executor = Executor::eager(load(program, device()).unwrap());
    executor.evaluate(inputs).unwrap()
}

/// Runs each quantized model through ptxc and checks it strays from f32 no
/// further than ONNX Runtime does.
fn assert_no_further_from_f32_than_ort(checks: &[QuantizedCheck]) {
    for check in checks {
        let (quantized, float) = check.reference_runs().unwrap_or_else(|error| panic!("{error}"));

        let actual = compiled_outputs(&check.quantized, &quantized.inputs);

        if let Err(mismatch) = QuantizedCheck::compare(&actual, &quantized.outputs, &float) {
            panic!("{}: {mismatch}", check.quantized.export.name());
        }
    }
}

#[test]
#[ignore = "needs the int8 QDQ models, ONNX Runtime's outputs of them and of the f32 models"]
fn int8_models_stray_from_f32_no_further_than_onnx_runtime() {
    assert_no_further_from_f32_than_ort(&[RESNET50_INT8_ACCURACY, BERT_BASE_INT8_ACCURACY]);
}

#[test]
#[ignore = "needs the FP8 QDQ models, ONNX Runtime's outputs of them and of the f32 models"]
fn fp8_models_stray_from_f32_no_further_than_onnx_runtime() {
    assert_no_further_from_f32_than_ort(&[RESNET50_FP8_ACCURACY, BERT_BASE_FP8_ACCURACY]);
}
