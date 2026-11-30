//! Random graphs with values stored channels-last (D92), lowered and run
//! stage by stage in the loop interpreter. Every op reads and writes any
//! layout, so a graph computes what it computes row-major: bit for bit,
//! unless a convolution, whose channels-last schedule sums its taps in
//! another order, rounds differently. Inputs and constants are among the
//! values laid out, as the loop interpreter takes them in their layouts:
//! a kernel addressing one in another layout reads the wrong elements.

use proptest::prelude::*;
use ptxc_core::{ElementCount, HostTensor, Layout};
use ptxc_graph::{Graph, Op, Use, ValueId};
use ptxc_graph_opt::{GreedyPartitioner, Partitioner, PassManager};
use ptxc_testkit::compare::{Tolerance, compare_outputs};
use ptxc_testkit::generate::{Generator, Seed};
use ptxc_testkit::lowered::run_partitioned;

/// The values whose layout can change: those of three axes or more that no
/// graph output returns.
fn layout_free(graph: &Graph) -> Vec<ValueId> {
    let returned =
        |id: ValueId| graph.uses(id).iter().any(|usage| matches!(usage, Use::GraphOutput(_)));
    graph
        .values()
        .filter(|(id, value)| {
            value.ty().shape().dims().len() >= 3 && !returned(*id) && graph.is_live(*id)
        })
        .map(|(id, _)| id)
        .collect()
}

/// `graph` after the standard passes, each of its layout-free values stored
/// channels-last where `chosen`, taken in turn, says so and row-major
/// where not.
fn laid_out(mut graph: Graph, chosen: &[bool]) -> Graph {
    let _reports = PassManager::standard().run(&mut graph).unwrap();
    for (value, &channels_last) in layout_free(&graph).into_iter().zip(chosen.iter().cycle()) {
        let layout = if channels_last { Layout::ChannelsLast } else { Layout::RowMajor };
        graph.set_layout(value, layout);
    }
    graph
}

/// `graph`'s outputs for `inputs`, partitioned, lowered and run in the loop
/// interpreter.
fn run(graph: Graph, inputs: &[HostTensor]) -> Result<Vec<HostTensor>, String> {
    let partitioned = GreedyPartitioner.partition(graph).map_err(|error| error.to_string())?;
    run_partitioned(&partitioned, inputs, ptxc_loop::run).map_err(|error| error.to_string())
}

/// Whether `graph` convolves.
fn convolves(graph: &Graph) -> bool {
    graph.nodes().any(|(_, node)| matches!(node.op(), Op::Conv(_) | Op::QConv(_)))
}

/// The tolerance a convolution's reordered sums are held to: each type's,
/// widened by the largest input, as the fuzzer widens it.
fn reordered(inputs: &[HostTensor]) -> impl Fn(ptxc_core::DType) -> Tolerance {
    let most = inputs.iter().map(|input| input.shape().element_count().get()).max();
    let longest = ElementCount::new(most.unwrap_or(1).max(1));
    move |dtype| Tolerance::for_dtype(dtype).for_reduction(longest)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(crate::cases(256)))]

    #[test]
    fn a_random_graph_computes_the_same_values_in_any_layout(
        seed in any::<u64>(),
        chosen in prop::collection::vec(any::<bool>(), 1..8),
    ) {
        let recipe = Generator::default().generate(Seed(seed));
        let Some(case) = recipe.build() else { return Ok(()) };
        let text = ptxc_graph::text::print(&laid_out(case.graph.clone(), &chosen));

        let row_major = run(laid_out(case.graph.clone(), &[false]), &case.inputs);
        let mixed = run(laid_out(case.graph.clone(), &chosen), &case.inputs);

        match (row_major, mixed) {
            (Ok(expected), Ok(actual)) => {
                let compared = if !convolves(&case.graph) {
                    compare_outputs(&actual, &expected, |_| Tolerance::Exact)
                } else if recipe.compares_with_reference() {
                    compare_outputs(&actual, &expected, reordered(&case.inputs))
                } else {
                    Ok(())
                };
                prop_assert!(compared.is_ok(), "{compared:?}\n{text}");
            }
            (Err(_), Err(_)) => {}
            (expected, actual) => prop_assert!(false, "row-major {expected:?}, laid out {actual:?}\n{text}"),
        }
    }
}
