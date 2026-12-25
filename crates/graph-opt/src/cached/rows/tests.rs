#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use super::{Reads, reads, with_rows};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;
use ptxc_core::{Axis, DType, Dim, HostTensor, Shape};
use ptxc_graph::{Graph, Layout, Op, TensorType, TypeRule};
use ptxc_interp::{InterpError, evaluate_op};
use ptxc_testkit::compare::{Tolerance, compare};
use ptxc_testkit::families;
use std::collections::BTreeSet;

/// Cases of each op family tried.
const CASES: usize = 200;

/// The op families some of whose axes `reads` knows.
const KNOWN: [&str; 20] = [
    "activation",
    "binary",
    "cast",
    "clip",
    "concat",
    "dequantize",
    "expand",
    "gather",
    "layer_norm",
    "matmul",
    "prelu",
    "qmatmul",
    "quantize",
    "reshape",
    "slice",
    "softmax",
    "split",
    "transpose",
    "unary",
    "variadic",
];

fn type_of(tensor: &HostTensor) -> TensorType {
    TensorType::new(tensor.dtype(), tensor.shape().clone(), Layout::RowMajor)
}

/// The first output of `op`.
fn evaluate(op: &Op, operands: &[&HostTensor]) -> Result<HostTensor, InterpError> {
    let types: Vec<TensorType> = operands.iter().map(|operand| type_of(operand)).collect();
    let outputs = op.infer(&types.iter().collect::<Vec<_>>()).unwrap();
    Ok(evaluate_op(op, operands, &outputs.iter().collect::<Vec<_>>())?.remove(0))
}

/// `tensor`'s rows at `positions` along `axis`.
fn rows(tensor: &HostTensor, axis: Axis, positions: &[i64]) -> HostTensor {
    let count = Dim::new(u64::try_from(positions.len()).unwrap());
    let positions = HostTensor::new(Shape::vector(count), positions.to_vec().into()).unwrap();
    evaluate(&Op::Gather(axis), &[tensor, &positions]).unwrap()
}

/// Checks that `op` over the rows `reads` names of its operands gives those
/// rows of `whole`, its first output; whether it names any.
fn rows_alone_agree(op: &Op, operands: &[&HostTensor], (whole, axis): (&HostTensor, Axis)) -> bool {
    let types: Vec<TensorType> = operands.iter().map(|operand| type_of(operand)).collect();
    let types: Vec<&TensorType> = types.iter().collect();
    let Some(reads) = reads(op, &types, (whole.shape(), axis)) else { return false };
    assert_eq!(reads.len(), operands.len(), "{op:?}");
    let extent = i64::try_from(whole.shape().dim(axis).unwrap().get()).unwrap();
    for positions in [vec![extent - 1], vec![1, 0]] {
        let read: Vec<HostTensor> = operands
            .iter()
            .zip(&reads)
            .map(|(&operand, reads)| match reads {
                Reads::Whole => operand.clone(),
                Reads::Along(own) => {
                    assert_eq!(operand.shape().dim(*own), whole.shape().dim(axis), "{op:?}");
                    rows(operand, *own, &positions)
                }
            })
            .collect();
        let count = Dim::new(u64::try_from(positions.len()).unwrap());
        let alone = with_rows(op, (whole.shape(), axis), count).unwrap();
        let alone = evaluate(&alone, &read.iter().collect::<Vec<_>>()).unwrap();
        if let Err(mismatch) = compare(&alone, &rows(whole, axis, &positions), Tolerance::Exact) {
            panic!("{op:?} along {axis:?} of {:?}: {mismatch}", whole.shape());
        }
    }
    true
}

/// Whether some axis of the outputs of `graph`, a single op, is known.
fn some_axis_is_known(graph: &Graph, inputs: &[HostTensor]) -> bool {
    let (_, node) = graph.nodes().next().unwrap();
    let operands: Option<Vec<&HostTensor>> = node
        .operands()
        .iter()
        .map(|&operand| graph.inputs().iter().position(|&input| input == operand))
        .map(|position| position.and_then(|position| inputs.get(position)))
        .collect();
    let Some(operands) = operands else { return false };
    // Some cases divide integers by zero, which has no value.
    let Ok(whole) = evaluate(node.op(), &operands) else { return false };
    let shape = whole.shape().clone();
    let mut is_known = false;
    for axis in shape.rank().axes() {
        if shape.dim(axis).is_some_and(|dim| dim.get() > 1) {
            is_known |= rows_alone_agree(node.op(), &operands, (&whole, axis));
        }
    }
    is_known
}

/// Every op of the fuzzer's, on every axis `reads` knows: rows computed
/// from the rows it names equal those of the whole output.
#[test]
fn rows_computed_alone_are_the_rows_of_the_whole() {
    let mut runner = TestRunner::deterministic();
    let mut known = BTreeSet::new();
    for family in families::all() {
        for _ in 0..CASES {
            let (graph, inputs) = family.graphs.new_tree(&mut runner).unwrap().current();
            if some_axis_is_known(&graph, &inputs) {
                let _: bool = known.insert(family.name);
            }
        }
    }
    for name in KNOWN {
        assert!(known.contains(name), "no axis of {name} is known, of {known:?}");
    }
}

#[test]
fn a_product_of_matrices_makes_its_rows_and_columns_alone() {
    let ty = |dims: [u64; 2]| {
        let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
        TensorType::new(DType::F32, shape, Layout::RowMajor)
    };
    let (lhs, rhs, output) = (ty([4, 3]), ty([3, 5]), ty([4, 5]));
    let along =
        |axis: usize| reads(&Op::MatMul, &[&lhs, &rhs], (output.shape(), Axis::new(axis))).unwrap();

    assert_eq!(along(0), [Reads::Along(Axis::new(0)), Reads::Whole]);
    assert_eq!(along(1), [Reads::Whole, Reads::Along(Axis::new(1))]);
}
