//! Graphs with values stored channels-last (D92), lowered and run stage by
//! stage in the loop interpreter.
//!
//! Every op reads and writes any layout, so a random graph computes what it
//! computes row-major: bit for bit, unless a convolution, whose
//! channels-last schedule sums its taps in another order, rounds
//! differently. Inputs and constants are among the values laid out, as the
//! loop interpreter takes them in their layouts: a kernel addressing one in
//! another layout reads the wrong elements. A residual block the layout
//! pass stores channels-last agrees with the reference, and its
//! convolutions copy their tiles in 16-byte runs.

use crate::harness::check_within;
use proptest::prelude::*;
use ptxc_core::float::F16;
use ptxc_core::{DType, Dim, ElementCount, HostTensor, Layout, Shape};
use ptxc_graph::{
    Activation, BinaryOp, ConvAttrs, Dilation, GlobalPoolKind, Graph, GraphBuilder, Groups, Op,
    Padding, Stride, TensorType, Use, ValueId, ValueName, WindowAxis,
};
use ptxc_graph_opt::{GreedyPartitioner, Partitioner, PassManager};
use ptxc_loop::print_kernel;
use ptxc_schedule::default_schedule;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::compare::{Tolerance, compare_outputs};
use ptxc_testkit::generate::{Generator, Seed};
use ptxc_testkit::lowered::run_partitioned;
use std::sync::Arc;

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

/// A tensor of `dims` in `dtype` holding small values, from `seed`.
fn values(dtype: DType, dims: &[u64], seed: u64) -> HostTensor {
    let count = dims.iter().product::<u64>();
    let floats: Vec<f32> = (0..count)
        .map(|k| f32::from(u16::try_from((k * 7 + seed * 13) % 17).unwrap()) / 16.0 - 0.5)
        .collect();
    let data = match dtype {
        DType::F16 => floats.iter().map(|&x| F16::from_f32(x)).collect::<Vec<_>>().into(),
        _ => floats.into(),
    };
    let shape = Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
    HostTensor::new(shape, data).unwrap()
}

/// Convolution attributes over two spatial axes, each with `stride` and
/// `pad` on both sides.
fn conv(stride: u64, pad: u64) -> Op {
    let axis = WindowAxis {
        stride: Stride::new(stride).unwrap(),
        dilation: Dilation::new(1).unwrap(),
        pad_begin: Padding::new(pad),
        pad_end: Padding::new(pad),
    };
    Op::Conv(ConvAttrs { axes: vec![axis, axis], groups: Groups::new(1).unwrap() })
}

/// One of ResNet's residual blocks in `dtype`, eight channels in and
/// sixteen through, then pooled and classified into ten, and its input:
/// `x` through a 3 by 3 convolution and a ReLU, then a strided one, added to
/// a strided 1 by 1 projection of the ReLU, through a ReLU, pooled and
/// multiplied by a matrix.
fn residual_block(dtype: DType) -> (Graph, HostTensor) {
    let mut builder = GraphBuilder::new();
    let image = [2, 8, 8, 8];
    let ty =
        TensorType::new(dtype, Shape::new(image.map(Dim::new).to_vec()).unwrap(), Layout::RowMajor);
    let x = builder.add_input(ty);
    builder.set_name(x, ValueName::new("x".to_owned()));
    let mut constant = |dims: &[u64], seed| builder.add_constant(values(dtype, dims, seed));
    let (w0, w1, projection) =
        (constant(&[16, 8, 3, 3], 1), constant(&[16, 16, 3, 3], 2), constant(&[16, 16, 1, 1], 3));
    let classes = constant(&[16, 10], 4);
    let mut node = |op: Op, operands: Vec<ValueId>| builder.add_node(op, operands).unwrap()[0];
    let first = node(conv(1, 1), vec![x, w0]);
    let first = node(Op::Activation(Activation::Relu), vec![first]);
    let second = node(conv(2, 1), vec![first, w1]);
    let shortcut = node(conv(2, 0), vec![first, projection]);
    let sum = node(Op::Binary(BinaryOp::Add), vec![second, shortcut]);
    let sum = node(Op::Activation(Activation::Relu), vec![sum]);
    let pooled = node(Op::GlobalPool(GlobalPoolKind::Average), vec![sum]);
    let flat =
        node(Op::Reshape(Shape::new(vec![Dim::new(2), Dim::new(16)]).unwrap()), vec![pooled]);
    let logits = node(Op::MatMul, vec![flat, classes]);
    builder.set_name(logits, ValueName::new("logits".to_owned()));
    (builder.finish(vec![logits]).unwrap(), values(dtype, &image, 5))
}

#[test]
fn a_residual_block_runs_channels_last_and_agrees_with_the_reference() {
    for dtype in [DType::F32, DType::F16] {
        let (graph, input) = residual_block(dtype);
        let mut optimized = graph.clone();
        let _reports = PassManager::standard().run(&mut optimized).unwrap();
        let laid_out =
            optimized.values().filter(|(_, value)| value.ty().layout() == Layout::ChannelsLast);

        let checked = check_within(graph, &[input], |dtype| {
            Tolerance::for_dtype(dtype).for_reduction(ElementCount::new(16 * 3 * 3))
        });

        assert!(laid_out.count() >= 6, "{}", ptxc_graph::text::print(&optimized));
        assert_eq!(checked, Ok(()), "{dtype:?}");
    }
}

#[test]
fn a_convolution_reading_channels_last_copies_its_tiles_in_16_byte_runs() {
    let (mut graph, _) = residual_block(DType::F16);
    let _reports = PassManager::standard().run(&mut graph).unwrap();
    let partitioned = GreedyPartitioner.partition(graph).unwrap();
    let target = preset(SmVersion::SM_89).unwrap();
    let mut convolutions = 0;

    for group in ptxc_lower::lower(&partitioned).unwrap() {
        for stage in group.stages() {
            let compute = stage.compute();
            let reads_channels_last =
                compute.inputs().iter().any(|input| input.layout == Layout::ChannelsLast);
            if !(compute.name().to_string().starts_with("conv") && reads_channels_last) {
                continue;
            }
            let kernel = default_schedule(Arc::clone(compute), &target).unwrap().lower();
            let text = print_kernel(&kernel);
            let copies: Vec<&str> = text.lines().filter(|line| line.contains("<- async")).collect();
            assert!(
                !copies.is_empty()
                    && copies
                        .iter()
                        .all(|copy| copy.ends_with("run 8") || copy.contains("run 8 if")),
                "{text}"
            );
            convolutions += 1;
        }
    }

    assert_eq!(convolutions, 2);
}
