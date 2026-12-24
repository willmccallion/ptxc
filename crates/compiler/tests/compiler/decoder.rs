//! A decoder compiled to the programs that generate text with it.

use ptxc_compiler::{Compilation, CompileError};
use ptxc_core::Dim;
use ptxc_graph::Graph;
use ptxc_graph::text::parse;
use ptxc_graph_opt::CacheError;
use ptxc_program::Program;
use ptxc_target::{SmVersion, preset};

/// Causal attention of one sequence of 200 positions to itself.
fn attention() -> Graph {
    parse(
        "\
graph(%x: f32[1, 1, 200, 2]) {
  %a = attention<layout=heads, mask=none, causality=causal, past=absent, present=absent, nonpad_lengths=absent, scale=0.5, precision=f32> %x, %x, %x : f32[1, 1, 200, 2]
  %out = reshape<shape=[1, 200, 2]> %a : f32[1, 200, 2]
  return %out
}
",
        &[],
    )
    .unwrap()
}

fn programs(graph: Graph) -> Result<Vec<Program>, CompileError> {
    let target = preset(SmVersion::SM_89).unwrap();
    Compilation::from_graph(graph, target).optimize()?.decoder_programs()
}

#[test]
fn a_decoder_gets_a_program_for_each_chunk_its_context_has_room_for() {
    let programs = programs(attention()).unwrap();

    let tokens_read = |program: &Program| program.inputs().iter().next().unwrap().shape.dims()[2];
    assert_eq!(programs.iter().map(tokens_read).collect::<Vec<_>>(), [1, 128].map(Dim::new));
}

#[test]
fn a_decoders_programs_keep_the_same_caches() {
    let programs = programs(attention()).unwrap();

    let [token, prompt] = [&programs[0], &programs[1]].map(|program| {
        let states = program.states().iter();
        states.map(|state| (state.name.clone(), state.shape.clone())).collect::<Vec<_>>()
    });
    assert_eq!(token.len(), 2);
    assert_eq!(token, prompt);
}

#[test]
fn a_model_that_is_no_decoder_is_refused() {
    let graph = parse("graph(%x: f32[4]) {\n  %y = relu %x : f32[4]\n  return %y\n}\n", &[]);

    let error = programs(graph.unwrap()).unwrap_err();

    assert!(matches!(error, CompileError::Cache(CacheError::NotDecoder)), "{error}");
}
