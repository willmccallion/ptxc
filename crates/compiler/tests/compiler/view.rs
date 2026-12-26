//! A reshape of a row-major tensor to a row-major tensor is a view, as is
//! a transpose that moves only axes of length 1: no step runs for it, and
//! its readers read its input's buffer.

use crate::{add, compile_unfused, graph};
use ptxc_core::{Axis, Dim, Shape};
use ptxc_graph::{GraphBuilder, Op, TransposeAttrs, UnaryOp, ValueId};
use ptxc_program::Step;

fn reshaped(builder: &mut GraphBuilder, value: ValueId) -> ValueId {
    let shape = Shape::new(vec![Dim::new(5), Dim::new(1)]).unwrap();
    builder.add_node(Op::Reshape(shape), vec![value]).unwrap()[0]
}

#[test]
fn a_reshape_between_nodes_runs_no_step_and_its_reader_reads_its_input() {
    let program = compile_unfused(graph(|b, x, y| {
        let sum = add(b, x, y);
        let viewed = reshaped(b, sum);
        vec![b.add_node(Op::Unary(UnaryOp::Neg), vec![viewed]).unwrap()[0]]
    }))
    .unwrap();

    let [Step::Launch { args: first, .. }, Step::Launch { args: second, .. }] = program.steps()
    else {
        panic!("{:?}", program.steps());
    };
    assert_eq!(second[0], first[2]);
}

#[test]
fn a_transpose_of_a_column_runs_no_step_and_its_reader_reads_its_input() {
    let program = compile_unfused(graph(|b, x, y| {
        let sum = add(b, x, y);
        let column = reshaped(b, sum);
        let swap = TransposeAttrs { permutation: vec![Axis::new(1), Axis::new(0)] };
        let row = b.add_node(Op::Transpose(swap), vec![column]).unwrap()[0];
        vec![b.add_node(Op::Unary(UnaryOp::Neg), vec![row]).unwrap()[0]]
    }))
    .unwrap();

    let [Step::Launch { args: first, .. }, Step::Launch { args: second, .. }] = program.steps()
    else {
        panic!("{:?}", program.steps());
    };
    assert_eq!(second[0], first[2]);
}

#[test]
fn a_reshape_the_graph_returns_is_copied_into_its_output() {
    let program = compile_unfused(graph(|b, x, y| {
        let sum = add(b, x, y);
        vec![reshaped(b, sum)]
    }))
    .unwrap();

    let [Step::Launch { args, .. }, Step::Copy { from, to }] = program.steps() else {
        panic!("{:?}", program.steps());
    };
    assert_eq!(*from, args[2]);
    assert_ne!(from, to);
}
