//! The cached graphs themselves, as text.

use ptxc_core::{Dim, HostTensor};
use ptxc_graph::text::{parse, print};
use ptxc_graph::{Graph, State, Value, ValueDef, ValueName};
use ptxc_graph_opt::cached;
use ptxc_testkit::decoder::decoder;
use ptxc_testkit::golden;
use std::sync::Arc;

/// One layer of attention over positions a cosine places, of two sequences.
const DECODER: &str = "\
graph(%x: f32[2, 4, 2]) {
  %table = const f32[4, 2] [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
  %w = const f32[2, 3] [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  %waves = cos %table : f32[4, 2]
  %placed = add %x, %waves : f32[2, 4, 2]
  %heads = reshape<shape=[2, 1, 4, 2]> %placed : f32[2, 1, 4, 2]
  %a = attention<layout=heads, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %heads, %heads, %heads : f32[2, 1, 4, 2]
  %joined = reshape<shape=[2, 4, 2]> %a : f32[2, 4, 2]
  %y = matmul %joined, %w : f32[2, 4, 3]
  return %y
}
";

fn check(chunk: u64, path: &str) {
    let graph = parse(DECODER, &[]).unwrap();

    let text = print(&cached(&graph, Dim::new(chunk)).unwrap());

    golden::check(path, &text).unwrap();
}

#[test]
fn several_tokens_are_written_to_the_cache_and_the_last_one_attends() {
    check(3, "cached/several.txt");
}

/// An optimised graph's output keeps the model's name for it whichever
/// value it became.
#[test]
fn the_output_keeps_the_name_the_model_gave_it() {
    let graph = parse(&DECODER.replace("return %y", "return %y as %logits"), &[]).unwrap();

    let cached = cached(&graph, Dim::new(3)).unwrap();

    let output = cached.outputs().ids().next().unwrap();
    assert_eq!(cached.output_name(output).map(ValueName::as_str), Some("logits"));
}

/// The constant of `graph` called `name`.
fn constant(graph: &Graph, name: &str) -> Arc<HostTensor> {
    let named = |value: &&Value| value.name().map(ValueName::as_str) == Some(name);
    let (_, value) = graph.values().find(|(_, value)| named(value)).unwrap();
    let ValueDef::Constant(constant) = value.def() else { panic!("{name} is no constant") };
    graph.shared_constant(constant)
}

#[test]
fn weights_are_shared_with_the_whole_model_and_not_copied() {
    let whole = parse(DECODER, &[]).unwrap();

    let cached = cached(&whole, Dim::new(1)).unwrap();

    assert!(Arc::ptr_eq(&constant(&whole, "w"), &constant(&cached, "w")));
}

#[test]
fn each_layer_has_caches_of_its_own_name() {
    let cached = cached(&decoder(1), Dim::new(1)).unwrap();

    let input = |state: &State| cached.value(cached.inputs()[state.input]).name().unwrap();
    let names: Vec<&str> = cached.states().iter().map(|state| input(state).as_str()).collect();
    assert_eq!(
        names,
        [
            "past_key_values.0.key",
            "past_key_values.0.value",
            "past_key_values.1.key",
            "past_key_values.1.value",
        ]
    );
}

#[test]
fn one_token_needs_no_choice_of_the_last() {
    check(1, "cached/one.txt");
}
