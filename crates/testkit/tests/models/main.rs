//! The target models against their references: each imports, and the
//! reference interpreter matches ONNX Runtime's cached outputs on a fixed
//! input set, or PyTorch's for the f16 exports. The models, input sets and
//! references come from `baselines/`; a missing one fails with the command
//! that makes it (TESTING.md lists them). Run with `--release`: the
//! interpreter is naive, and ResNet-50 on 16 images takes minutes.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use ptxc_core::Evaluate;
use ptxc_graph::{Graph, Op};
use ptxc_graph_opt::PassManager;
use ptxc_interp::Interpreter;
use ptxc_onnx::import_model;
use ptxc_testkit::models::{
    BERT_BASE, BERT_BASE_F16, GPT2, MLP, ModelCheck, RESNET50, RESNET50_F16, RESNET50_UNFOLDED,
};

fn import(check: &ModelCheck) -> Graph {
    let path = check.model().unwrap_or_else(|error| panic!("{error}"));
    import_model(&std::fs::read(&path).unwrap(), &check.inputs.import_options())
        .unwrap_or_else(|error| panic!("{}: {error}", check.export.name()))
}

#[test]
#[ignore = "needs the exported models: uv run --project baselines ptxc-baselines export --model <name> [--dtype f16]"]
fn every_target_model_imports_and_verifies() {
    for check in
        [&MLP, &RESNET50, &RESNET50_UNFOLDED, &RESNET50_F16, &BERT_BASE, &BERT_BASE_F16, &GPT2]
    {
        let graph = import(check);

        assert!(graph.verify().is_ok(), "{}: {:?}", check.export.name(), graph.verify());
    }
}

/// Runs `check` on the interpreter and compares every output with its
/// tool's.
fn matches_its_reference(check: &ModelCheck) {
    graph_matches_its_reference(check, &import(check));
}

/// Runs `graph`, `check`'s model or a rewrite of it, on the interpreter and
/// compares every output with its tool's.
fn graph_matches_its_reference(check: &ModelCheck, graph: &Graph) {
    let run = check.reference_run().unwrap_or_else(|error| panic!("{error}"));

    let actual = Interpreter::new(graph).evaluate(&run.inputs).unwrap();

    if let Err(mismatch) = check.compare(&actual, &run.outputs) {
        panic!("{}: {mismatch}", check.export.name());
    }
}

#[test]
#[ignore = "needs the MLP export, its input set and its ONNX Runtime reference"]
fn mlp_matches_onnx_runtime() {
    matches_its_reference(&MLP);
}

#[test]
#[ignore = "needs the ResNet-50 export, 16 ImageNetV2 images and their ONNX Runtime reference"]
fn resnet50_matches_onnx_runtime_on_16_images() {
    matches_its_reference(&RESNET50);
}

/// How many of `graph`'s nodes are batch normalisations.
fn batch_norms(graph: &Graph) -> usize {
    graph.nodes().filter(|(_, node)| matches!(node.op(), Op::BatchNorm(_))).count()
}

#[test]
#[ignore = "needs the unfolded ResNet-50 export, 16 ImageNetV2 images and their ONNX Runtime reference"]
fn resnet50_s_batch_normalisations_fold_into_its_convolutions_and_still_match_onnx_runtime() {
    let mut graph = import(&RESNET50_UNFOLDED);
    let unfolded = batch_norms(&graph);

    let _reports = PassManager::standard().run(&mut graph).unwrap();

    assert_eq!((unfolded, batch_norms(&graph)), (53, 0));
    graph_matches_its_reference(&RESNET50_UNFOLDED, &graph);
}

#[test]
#[ignore = "needs the BERT-base export, its input set and its ONNX Runtime reference"]
fn bert_base_matches_onnx_runtime() {
    matches_its_reference(&BERT_BASE);
}

#[test]
#[ignore = "needs the GPT-2 export, its input set and its ONNX Runtime reference"]
fn gpt2_matches_onnx_runtime() {
    matches_its_reference(&GPT2);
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
