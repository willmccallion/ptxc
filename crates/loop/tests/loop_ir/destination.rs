//! Outputs written into a larger tensor: the rest of it kept, elements
//! that would fall outside dropped, and the definitions refused.

use crate::compute_build::{binary, load, shape};
use crate::interp::{ints, target, tensor};
use ptxc_core::{Axis, DType, Dim, HostTensor, Idx, Layout};
use ptxc_loop::{
    BinaryOp, ChainError, ChainInput, ChainParamId, ChainStageId, ComputeBuilder, ComputeChain,
    ComputeDef, ComputeError, ComputeName, Destination, ExprId, InlineError, ReduceOp, RunError,
    Scalar, Schedule, TensorExpr, TensorName, TensorParam, TensorParamId, VarName, inline, run,
    run_over, unrolled,
};
use std::sync::Arc;

const SAMPLES: u64 = 2;
const HELD: u64 = 5;
const NEW: u64 = 2;
const WIDTH: u64 = 3;

/// A builder of `[SAMPLES, NEW, WIDTH]` new rows, with each axis's index.
struct Rows {
    builder: ComputeBuilder,
    read: TensorParamId,
    starts: TensorParamId,
    at: [ExprId; 3],
}

fn rows() -> Rows {
    let mut builder = ComputeBuilder::new(ComputeName::new("append"));
    let read = builder.input(TensorName::new("rows"), DType::I32, shape(&[SAMPLES, NEW, WIDTH]));
    let starts = builder.input(TensorName::new("starts"), DType::I64, shape(&[SAMPLES]));
    let (_, b) = builder.spatial(VarName::new("b"), Dim::new(SAMPLES));
    let (_, n) = builder.spatial(VarName::new("n"), Dim::new(NEW));
    let (_, w) = builder.spatial(VarName::new("w"), Dim::new(WIDTH));
    Rows { builder, read, starts, at: [b, n, w] }
}

fn held(start: ExprId) -> Destination {
    Destination { shape: shape(&[SAMPLES, HELD, WIDTH]), axis: Axis::new(1), start }
}

/// Each sample's new rows written into its held rows from its own start.
fn append() -> ComputeDef {
    let Rows { mut builder, read, starts, at } = rows();
    let start = builder.loaded_index(VarName::new("start"), starts, vec![at[0]]);
    builder.output_into(TensorName::new("held"), load(read, &at), held(start));
    builder.finish().unwrap()
}

/// `values` from 1, as the new rows.
fn new_rows() -> HostTensor {
    tensor(&[SAMPLES, NEW, WIDTH], (1..=12).collect::<Vec<i32>>())
}

/// Held rows of -1 after `compute` runs over them with `starts`.
fn appended(compute: &Arc<ComputeDef>, starts: [i64; 2]) -> Vec<i64> {
    let kernel = Schedule::new(Arc::clone(compute)).validate(&target()).unwrap().lower();
    let before = tensor(&[SAMPLES, HELD, WIDTH], vec![-1_i32; 30]);
    let inputs = [new_rows(), tensor(&[SAMPLES], starts.to_vec())];
    let after = run_over(&kernel, &inputs, std::slice::from_ref(&before)).unwrap();
    let after_unrolled = run_over(&unrolled(&kernel), &inputs, &[before]).unwrap();
    assert_eq!(ints(&after_unrolled[0]), ints(&after[0]));
    ints(&after[0])
}

/// `count` untouched elements.
fn kept(count: usize) -> Vec<i64> {
    vec![-1; count]
}

#[test]
fn new_rows_go_in_from_each_samples_start_and_the_rest_is_kept() {
    let after = appended(&Arc::new(append()), [0, 3]);

    let expected = [(1..=6).collect(), kept(9), kept(9), (7..=12).collect()].concat();
    assert_eq!(after, expected);
}

#[test]
fn rows_that_would_fall_outside_are_dropped() {
    let after = appended(&Arc::new(append()), [-1, 4]);
    assert_eq!(after, [(4..=6).collect(), kept(12), kept(12), (7..=9).collect()].concat());

    assert_eq!(appended(&Arc::new(append()), [5, -2]), kept(30));
}

#[test]
fn a_kernel_writing_part_of_a_tensor_needs_what_it_held() {
    let kernel = Schedule::new(Arc::new(append())).validate(&target()).unwrap().lower();
    let inputs = [new_rows(), tensor(&[SAMPLES], vec![0_i64, 0])];

    let unwritten = RunError::Unwritten { buffer: TensorName::new("held"), index: 6 };
    assert_eq!(run(&kernel, &inputs).err(), Some(unwritten));
    let missing = RunError::InputCount { expected: 1, actual: 0 };
    assert_eq!(run_over(&kernel, &inputs, &[]).err(), Some(missing));
}

#[test]
fn a_destination_prints_after_its_outputs_name() {
    let text = ptxc_loop::print_compute(&append());

    ptxc_testkit::golden::check("compute/append.txt", &text).unwrap();
}

/// `[SAMPLES, NEW, WIDTH]` rows doubled.
fn doubled() -> ComputeDef {
    let Rows { mut builder, read, at, .. } = rows();
    let two = TensorExpr::Const(Scalar::int(DType::I32, 2).unwrap());
    builder.output(TensorName::new("out"), binary(BinaryOp::Mul, load(read, &at), two));
    builder.finish().unwrap()
}

#[test]
fn a_producer_inlines_into_the_rows_written() {
    let inlined = inline(&append(), &[TensorParamId::new(0)], &doubled()).unwrap();

    let kernel = Schedule::new(Arc::new(inlined.compute)).validate(&target()).unwrap().lower();
    let starts = tensor(&[SAMPLES], vec![1_i64, 0]);
    let unread = tensor(&[SAMPLES], vec![0_i64, 0]);
    let before = tensor(&[SAMPLES, HELD, WIDTH], vec![-1_i32; 30]);
    let after = run_over(&kernel, &[starts, new_rows(), unread], &[before]).unwrap();
    let rows = |range: std::ops::RangeInclusive<i64>| range.map(|n| n * 2).collect::<Vec<_>>();
    assert_eq!(ints(&after[0]), [kept(3), rows(1..=6), kept(6), rows(7..=12), kept(9)].concat());
}

#[test]
fn a_producer_of_the_start_is_refused() {
    let mut builder = ComputeBuilder::new(ComputeName::new("starts"));
    let read = builder.input(TensorName::new("x"), DType::I64, shape(&[SAMPLES]));
    let (_, b) = builder.spatial(VarName::new("b"), Dim::new(SAMPLES));
    builder.output(TensorName::new("out"), load(read, &[b]));
    let starts = builder.finish().unwrap();

    let error = inline(&append(), &[TensorParamId::new(1)], &starts).err();

    assert_eq!(error, Some(InlineError::Gather));
}

#[test]
fn an_output_written_into_a_larger_tensor_is_not_inlined() {
    let error = inline(&doubled(), &[TensorParamId::new(0)], &append()).err();

    assert_eq!(error, Some(InlineError::Destination));
}

#[test]
fn a_destination_must_have_its_outputs_shape_off_its_axis() {
    let refused = |dims: &[u64], axis: usize| {
        let Rows { mut builder, read, at, .. } = rows();
        let start = builder.exprs().constant(0);
        let into = Destination { shape: shape(dims), axis: Axis::new(axis), start };
        builder.output_into(TensorName::new("held"), load(read, &at), into);
        builder.finish().err()
    };

    let mismatch = Some(ComputeError::DestinationShape(TensorName::new("held")));
    assert_eq!(refused(&[SAMPLES, HELD, WIDTH + 1], 1), mismatch);
    assert_eq!(refused(&[SAMPLES, HELD], 1), mismatch);
    assert_eq!(refused(&[SAMPLES, NEW, WIDTH], 3), mismatch);
    assert_eq!(refused(&[SAMPLES, HELD, WIDTH], 1), None);
}

#[test]
fn a_start_that_moves_along_its_axis_is_refused() {
    let moving = Some(ComputeError::DestinationStart(TensorName::new("held")));

    let Rows { mut builder, read, at, .. } = rows();
    builder.output_into(TensorName::new("held"), load(read, &at), held(at[1]));
    assert_eq!(builder.finish().err(), moving);

    let Rows { mut builder, read, starts, at } = rows();
    let start = builder.loaded_index(VarName::new("start"), starts, vec![at[1]]);
    builder.output_into(TensorName::new("held"), load(read, &at), held(start));
    assert_eq!(builder.finish().err(), moving);
}

#[test]
fn a_reduction_is_not_written_into_a_larger_tensor() {
    let mut builder = ComputeBuilder::new(ComputeName::new("sum"));
    let x = builder.input(TensorName::new("x"), DType::I32, shape(&[2, 4]));
    let (_, i) = builder.spatial(VarName::new("i"), Dim::new(2));
    let (axis, k) = builder.reduce_axis(VarName::new("k"), Dim::new(4));
    let start = builder.exprs().constant(0);
    let body = Box::new(load(x, &[i, k]));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body };
    let into = Destination { shape: shape(&[5]), axis: Axis::new(0), start };
    builder.output_into(TensorName::new("held"), sum, into);

    let expected = ComputeError::ReductionIntoDestination(TensorName::new("held"));
    assert_eq!(builder.finish().err(), Some(expected));
}

#[test]
fn a_stage_that_fills_part_of_a_tensor_is_not_read_in_a_chain() {
    let param = |name: &str, dtype, dims: &[u64]| TensorParam {
        name: TensorName::new(name),
        dtype,
        shape: shape(dims),
        layout: Layout::RowMajor,
    };
    let rows = param("rows", DType::I32, &[SAMPLES, NEW, WIDTH]);
    let params = [rows, param("starts", DType::I64, &[SAMPLES])].into_iter().collect();
    let [rows, starts] = [0, 1].map(|at| ChainInput::Param(ChainParamId::new(at)));
    let reader = vec![ChainInput::Stage(ChainStageId::new(0)), starts];

    let refused = ComputeChain::new(
        params,
        vec![(Arc::new(append()), vec![rows, starts]), (Arc::new(doubled()), reader)],
    );

    assert_eq!(refused.unwrap_err(), ChainError::Destination { stage: 0 });
}
