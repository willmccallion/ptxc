//! `TensorScatter` of updates that fit the cache, in both modes, and in
//! place where the cache is kept between runs.

use crate::harness::check_against_reference;
use proptest::prelude::*;
use ptxc_core::{Dim, Evaluate, HostTensor, Idx, Shape};
use ptxc_graph::text::parse;
use ptxc_graph::{Graph, GraphInputIndex, GraphOutputIndex, State, StateError};
use ptxc_graph_opt::{GreedyPartitioner, Partitioner, PassManager};
use ptxc_interp::Interpreter;
use ptxc_lower::LowerError;
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::families::cases::single_node;
use ptxc_testkit::families::scatter::{linear_scatter_cases, tensor_scatter_cases};
use ptxc_testkit::lowered::run_with_states;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(crate::cases(1024)))]

    #[test]
    fn tensor_scatter_agrees_with_the_reference((op, inputs) in tensor_scatter_cases()) {
        let graph = single_node(op, &inputs);
        check_against_reference(graph, &inputs).map_err(TestCaseError::fail)?;
    }

    #[test]
    fn a_scatter_in_place_leaves_what_the_reference_computes(
        (op, inputs) in linear_scatter_cases()
    ) {
        let mut graph = single_node(op, &inputs);
        graph.keep(first_state()).unwrap();
        let _kernels = check_in_place(graph, &inputs).map_err(TestCaseError::fail)?;
    }
}

/// The first input kept as the first output.
fn first_state() -> State {
    State { input: GraphInputIndex::new(0), output: GraphOutputIndex::new(0) }
}

/// Checks that `graph`'s kernels, each update of a state storing into what
/// the state held, compute what the reference interpreter does from the
/// graph as a function, and returns how many ran.
fn check_in_place(mut graph: Graph, inputs: &[HostTensor]) -> Result<usize, String> {
    let expected = Interpreter::new(&graph).evaluate(inputs).map_err(|error| error.to_string())?;
    let _reports = PassManager::standard().run(&mut graph).map_err(|error| error.to_string())?;
    let partitioned = GreedyPartitioner.partition(graph).map_err(|error| error.to_string())?;
    let mut kernels = 0;
    let actual = run_with_states(&partitioned, inputs, |kernel, reads, held| {
        kernels += 1;
        held.map_or_else(
            || ptxc_loop::run(kernel, reads),
            |held| ptxc_loop::run_over(kernel, reads, &[held]),
        )
    });
    let actual = actual.map_err(|error| error.to_string())?;
    for (actual, expected) in actual.iter().zip(&expected) {
        compare(actual, expected, Tolerance::for_dtype(expected.dtype()))
            .map_err(|mismatch| format!("{mismatch}\ninputs: {inputs:?}"))?;
    }
    Ok(kernels)
}

/// Two rows a sample, doubled, written into five kept ones, which are then
/// summed.
const CACHED: &str = "\
graph(%cache: i32[2, 5, 3], %rows: i32[2, 2, 3], %at: i64[2]) {
  %two = const i32[] [2]
  %doubled = mul %rows, %two : i32[2, 2, 3]
  %held = tensor_scatter<axis=1, mode=linear> %cache, %doubled, %at : i32[2, 5, 3]
  %sum = reduce_sum<axes=[1], keep_dims=drop> %held : i32[2, 3]
  return %held into %cache, %sum
}
";

/// `count` integers from `first`, in `dims`.
fn integers<const N: usize>(dims: [u64; N], first: i32, count: i32) -> HostTensor {
    let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
    HostTensor::new(shape, (first..first + count).collect::<Vec<_>>().into()).unwrap()
}

#[test]
fn an_update_takes_in_the_arithmetic_making_it_and_its_readers_see_it() {
    let starts = HostTensor::vector(vec![0_i64, 3].into());
    let inputs = [integers([2, 5, 3], 100, 30), integers([2, 2, 3], 1, 12), starts];

    let kernels = check_in_place(parse(CACHED, &[]).unwrap(), &inputs).unwrap();

    assert_eq!(kernels, 2, "one storing the doubled rows, one summing the cache");
}

#[test]
fn a_kept_cache_read_besides_its_update_is_refused() {
    let text = CACHED.replace(
        "reduce_sum<axes=[1], keep_dims=drop> %held",
        "reduce_sum<axes=[1], keep_dims=drop> %cache",
    );
    let partitioned = GreedyPartitioner.partition(parse(&text, &[]).unwrap()).unwrap();

    let refused = ptxc_lower::lower(&partitioned).err();

    let expected = LowerError::State(StateError::ReadElsewhere(GraphInputIndex::new(0)));
    assert_eq!(refused, Some(expected));
}
