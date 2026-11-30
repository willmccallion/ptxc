//! Programs taking and giving tensors channels-last (D92): the runtime
//! arranges each input into its binding's layout and restores each output,
//! so a caller passes and gets row-major tensors either way.

use crate::device::{device, target};
use ptxc_compiler::Compilation;
use ptxc_core::float::F16;
use ptxc_core::{DType, Dim, Evaluate, HostTensor, Layout, Shape, TensorData};
use ptxc_graph::{
    ConvAttrs, Dilation, Graph, GraphBuilder, Groups, Op, Padding, Stride, TensorType, ValueName,
    WindowAxis,
};
use ptxc_interp::Interpreter;
use ptxc_runtime::{Executor, load};
use ptxc_testkit::compare::{Tolerance, compare_outputs};

/// `[dims]` of f16 values in [-0.5, 0.5), from `seed`.
fn halves(dims: &[u64], seed: u64) -> HostTensor {
    let count = dims.iter().product::<u64>();
    let values: Vec<F16> = (0..count)
        .map(|k| F16::from_f32(f32::from(u16::try_from((k * 7 + seed) % 16).unwrap()) / 16.0 - 0.5))
        .collect();
    let shape = Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
    HostTensor::new(shape, TensorData::from(values)).unwrap()
}

/// A 3 by 3 convolution of 16 channels into 32, padded by one, its input,
/// weights and output all in `layout`.
fn convolution(layout: Layout) -> Graph {
    let axis = WindowAxis {
        stride: Stride::new(1).unwrap(),
        dilation: Dilation::new(1).unwrap(),
        pad_begin: Padding::new(1),
        pad_end: Padding::new(1),
    };
    let attrs = ConvAttrs { axes: vec![axis, axis], groups: Groups::new(1).unwrap() };
    let mut builder = GraphBuilder::new();
    let mut input = |name: &str, dims: [u64; 4]| {
        let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
        let value = builder.add_input(TensorType::new(DType::F16, shape, layout));
        builder.set_name(value, ValueName::new(name.to_owned()));
        value
    };
    let (x, w) = (input("x", [2, 16, 8, 8]), input("w", [32, 16, 3, 3]));
    let y = builder.add_node(Op::Conv(attrs), vec![x, w]).unwrap()[0];
    builder.set_name(y, ValueName::new("y".to_owned()));
    builder.set_layout(y, layout);
    builder.finish(vec![y]).unwrap()
}

#[test]
fn a_convolution_taking_and_giving_channels_last_gives_what_the_interpreter_does() {
    let inputs = [halves(&[2, 16, 8, 8], 1), halves(&[32, 16, 3, 3], 2)];
    let graph = convolution(Layout::ChannelsLast);
    let expected = Interpreter::new(&graph).evaluate(&inputs).unwrap();
    let compilation = Compilation::from_graph(graph, target());
    let program = compilation.optimize().unwrap().partition().unwrap().lower().unwrap();
    let program = program.schedule().unwrap().emit().unwrap();
    let ends = program.inputs().iter().chain(program.outputs().iter());
    let bound_channels_last =
        ends.into_iter().all(|binding| binding.layout == Layout::ChannelsLast);
    let executor = Executor::eager(load(program, device()).unwrap());

    let eager = executor.run(&inputs).unwrap();
    let graphed = executor.capture().unwrap().run(&inputs).unwrap();

    assert!(bound_channels_last);
    let tolerance =
        |dtype| Tolerance::for_dtype(dtype).for_reduction(ptxc_core::ElementCount::new(16 * 9));
    assert_eq!(compare_outputs(&eager, &expected, tolerance), Ok(()));
    assert_eq!(compare_outputs(&graphed, &eager, |_| Tolerance::Exact), Ok(()));
}
