//! Target models compiled from their exports and run on the GPU, against
//! PyTorch running the same modules, or ONNX Runtime the same files, on the
//! same inputs. The models, input sets and references come from `baselines/`; a missing one
//! fails with the command that makes it.

use crate::device::device;
use crate::programs::{compiled, run_program};
use ptxc_compiler::Compilation;
use ptxc_core::{Dim, HostTensor, TensorData, TokenId};
use ptxc_graph::Graph;
use ptxc_graph_opt::{PassManager, cached};
use ptxc_onnx::{ImportOptions, import_model};
use ptxc_runtime::{Decoder, Executor, LoadedProgram, load_together};
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::models::{BERT_BASE_F16, GPT2_F16, ModelCheck, QWEN3, QWEN3_BF16, RESNET50_F16};
use ptxc_testkit::quantized::{
    BERT_BASE_FP8_ACCURACY, BERT_BASE_INT8_ACCURACY, QuantizedCheck, RESNET50_FP8_ACCURACY,
    RESNET50_INT8_ACCURACY,
};
use ptxc_testkit::reading::{read_in_runs, row};
use std::path::Path;

/// Compiles `check`'s model, runs it on the eager executor, and compares
/// every output with its tool's.
fn matches_its_reference(check: &ModelCheck) {
    let run = check.reference_run().unwrap_or_else(|error| panic!("{error}"));

    let actual = compiled_outputs(check, &run.inputs);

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

#[test]
#[ignore = "needs the Qwen3 export, its input set and its ONNX Runtime reference"]
fn qwen3_matches_onnx_runtime() {
    matches_its_reference(&QWEN3);
}

#[test]
#[ignore = "needs the bf16 Qwen3 export, its input set and its PyTorch reference"]
fn qwen3_in_bf16_matches_pytorch() {
    matches_its_reference(&QWEN3_BF16);
}

/// The tokens a prompt run of Qwen3 reads.
const PROMPT_CHUNK: usize = 32;

/// Two full prompt runs, one short of full, tokens one by one, and a prompt
/// run after them.
const PROMPT_AND_TOKENS: [usize; 9] = [32, 32, 20, 1, 1, 1, 1, 1, 32];

#[test]
#[ignore = "needs the bf16 Qwen3 export, its input set and its PyTorch reference"]
fn qwen3_in_bf16_read_through_its_cache_matches_pytorch_reading_it_whole() {
    let reference = QWEN3_BF16.reference_run().unwrap_or_else(|error| panic!("{error}"));
    let TensorData::I64(tokens) = reference.inputs[0].data() else { panic!("tokens are i64") };
    let mut whole = imported(&QWEN3_BF16);
    let _reports = PassManager::standard().run(&mut whole).unwrap();
    let program =
        |chunk: usize| compiled(cached(&whole, Dim::new(u64::try_from(chunk).unwrap())).unwrap());
    let programs = vec![program(PROMPT_CHUNK), program(1)];
    let loaded: [LoadedProgram; 2] = load_together(programs, device()).unwrap().try_into().unwrap();
    let [several, one] = loaded.map(Executor::eager);

    let logits =
        read_in_runs((&vec![tokens.clone()], PROMPT_CHUNK), &PROMPT_AND_TOKENS, |reads, inputs| {
            let executor = if reads == 1 { &one } else { &several };
            executor.run(inputs).unwrap().remove(0)
        });

    assert_eq!(logits.len(), PROMPT_AND_TOKENS.len());
    for (at, after) in logits {
        let expected = row(&reference.outputs[0], at);
        QWEN3_BF16
            .compare(&[after], &[expected])
            .unwrap_or_else(|mismatch| panic!("after {at}: {mismatch}"));
    }
}

/// A context every prompt program fits.
const LONG_CONTEXT: Dim = Dim::new(2048);

/// Two thirds of the reference's tokens at once, then a few one by one.
const PROMPT_THEN_TOKENS: [usize; 4] = [85, 1, 1, 1];

/// The logits after a token depend on none past it, so a reference of a
/// shorter context judges them, whatever filler a run ends in.
#[test]
#[ignore = "needs the bf16 Qwen3 export, its input set and its PyTorch reference"]
fn each_of_qwen3s_prompt_programs_matches_pytorch_and_leaves_a_cache_tokens_go_on_from() {
    let reference = QWEN3_BF16.reference_run().unwrap_or_else(|error| panic!("{error}"));
    let TensorData::I64(tokens) = reference.inputs[0].data() else { panic!("tokens are i64") };
    let tokens: Vec<TokenId> = tokens.iter().copied().map(TokenId::new).collect();
    let mut options = QWEN3_BF16.inputs.import_options();
    let _shorter = options.symbolic_dims.insert("sequence".to_owned(), LONG_CONTEXT);
    let whole = imported_with(&QWEN3_BF16, options);
    let compilation = Compilation::from_graph(whole, preset(SmVersion::SM_89).unwrap());
    let mut programs = compilation.optimize().unwrap().decoder_programs().unwrap();
    let token = programs.remove(0);
    assert_eq!(programs.len(), 3);

    for prompt in programs {
        let mut model = Decoder::load(vec![token.clone(), prompt], LONG_CONTEXT, device()).unwrap();
        for length in PROMPT_THEN_TOKENS {
            let start = model.held();

            let after = model.read(&tokens[start..start + length]).unwrap();

            let expected = row(&reference.outputs[0], start + length - 1);
            QWEN3_BF16
                .compare(&[after], &[expected])
                .unwrap_or_else(|mismatch| panic!("{length} after {start}: {mismatch}"));
        }
    }
}

/// `check`'s model imported for its input set.
fn imported(check: &ModelCheck) -> Graph {
    imported_with(check, check.inputs.import_options())
}

/// `check`'s model imported with `options`, its weights read from beside it.
fn imported_with(check: &ModelCheck, mut options: ImportOptions) -> Graph {
    let path = check.model().unwrap_or_else(|error| panic!("{error}"));
    options.model_dir = path.parent().map(Path::to_path_buf);
    import_model(&std::fs::read(&path).unwrap(), &options).unwrap()
}

/// `check`'s model compiled for its input set and run on `inputs` on the
/// eager executor.
fn compiled_outputs(check: &ModelCheck, inputs: &[HostTensor]) -> Vec<HostTensor> {
    run_program(imported(check), inputs)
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
