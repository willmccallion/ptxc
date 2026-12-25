//! Inputs whose 4-bit integers share bytes: how their loads lower, and that
//! every way a kernel reads one gives the element that was packed.

use crate::compute_build::{binary, load, shape};
use crate::interp::{ints, target, tensor};
use crate::lower::lower;
use crate::schedule_support::open;
use ptxc_core::float::Overflow;
use ptxc_core::{ByteDType, DType, Dim, ElementCount, HostTensor, I4, Idx};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, Primitive, ReduceOp, Scalar, SplitFactor,
    TensorExpr, TensorName, ThreadAxis, VarName, print_kernel, run, unrolled, verify,
};
use std::sync::Arc;

fn as_i32(value: TensorExpr) -> TensorExpr {
    TensorExpr::Cast { to: DType::I32, overflow: Overflow::Saturate, value: Box::new(value) }
}

/// An `i4` tensor of `dims` holding -8 to 7 over and over.
fn int4s(dims: &[u64]) -> HostTensor {
    let count = dims.iter().product();
    tensor(dims, values(count).map(|value| I4::new(value).unwrap()).collect::<Vec<_>>())
}

/// The first `count` of -8 to 7 over and over.
fn values(count: u64) -> impl Iterator<Item = i8> {
    (0..count).map(|n| i8::try_from(n % 16).unwrap() - 8)
}

/// `out[i, j] = x[i, j]` in `i32`, `x` an `i4[rows, columns]`.
fn copied(rows: u64, columns: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("copied"));
    let x = compute.input(TensorName::new("x"), DType::I4, shape(&[rows, columns]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(columns));
    compute.output(TensorName::new("out"), as_i32(load(x, &[i, j])));
    Arc::new(compute.finish().unwrap())
}

/// `out[i] = sum over k of (k + 1) * x[i, k]` in `i32`, `x` an
/// `i4[rows, columns]`: the weights tell apart sums of swapped halves.
fn weighted_rows(rows: u64, columns: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("weighted_rows"));
    let x = compute.input(TensorName::new("x"), DType::I4, shape(&[rows, columns]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(columns));
    let one = compute.exprs().constant(1);
    let weight = compute.exprs().add(k, one);
    let weight = TensorExpr::Index { index: weight, dtype: DType::I32 };
    let body = Box::new(binary(BinaryOp::Mul, weight, as_i32(load(x, &[i, k]))));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

/// What `weighted_rows` gives for `int4s`.
fn weighted_row_sums(rows: u64, columns: u64) -> Vec<i64> {
    let elements: Vec<i64> = values(rows * columns).map(i64::from).collect();
    let row_sum = |row: &[i64]| row.iter().zip(1_i64..).map(|(x, weight)| x * weight).sum();
    elements.chunks(usize::try_from(columns).unwrap()).map(row_sum).collect()
}

#[test]
fn an_input_of_4_bit_integers_is_a_buffer_of_pairs() {
    let buffers = [6, 7].map(|columns| {
        let (schedule, _) = open(&copied(1, columns));
        let kernel = lower(schedule);
        let packed = &kernel.buffers()[kernel.params()[0].buffer];
        (packed.dtype, packed.size)
    });

    let bytes = ByteDType::new(DType::I8).unwrap();
    assert_eq!(buffers, [(bytes, ElementCount::new(3)), (bytes, ElementCount::new(4))]);
}

#[test]
fn a_load_takes_the_half_of_the_pair_its_element_was_packed_in() {
    // Rows of 5: every other row starts in the high half of a byte.
    let (schedule, _) = open(&copied(7, 5));

    let kernel = lower(schedule);
    let copies = run(&kernel, &[int4s(&[7, 5])]).unwrap();

    assert_eq!(ints(&copies[0]), values(35).map(i64::from).collect::<Vec<_>>());
    let text = print_kernel(&kernel);
    assert!(text.contains("int4(%x["), "{text}");
}

#[test]
fn an_unrolled_load_is_of_a_half_known_when_the_kernel_is_built() {
    let (mut schedule, nest) = open(&weighted_rows(3, 4));
    schedule.apply(Primitive::Unroll { loop_: nest[1] }).unwrap();

    let expanded = unrolled(&lower(schedule));

    verify(&expanded).unwrap();
    let sums = run(&expanded, &[int4s(&[3, 4])]).unwrap();
    assert_eq!(ints(&sums[0]), weighted_row_sums(3, 4));
    let text = print_kernel(&expanded);
    let halves = ["], 0)", "], 1)"].map(|half| text.matches(half).count());
    assert_eq!(halves, [2, 2], "{text}");
}

#[test]
fn a_staged_tile_holds_each_4_bit_integer_in_a_byte_of_its_own() {
    // Rows of 24 hold whole runs of the tile's 8 elements; those of 21 do not.
    for columns in [21, 24] {
        let (mut schedule, nest) = open(&weighted_rows(6, columns));
        let steps = schedule.split(nest[1], vec![SplitFactor::new(8).unwrap()]).unwrap();
        schedule.apply(Primitive::Bind { loop_: nest[0], axis: ThreadAxis::ThreadX }).unwrap();
        let x = Idx::new(0);
        schedule.apply(Primitive::CacheRead { tensor: x, at: steps[0] }).unwrap();

        let kernel = schedule.validate(&target()).unwrap().lower();
        let sums = run(&kernel, &[int4s(&[6, columns])]).unwrap();

        assert_eq!(kernel.smem().get(), 6 * 8);
        assert_eq!(ints(&sums[0]), weighted_row_sums(6, columns));
    }
}

#[test]
fn a_padded_load_gives_its_4_bit_padding_outside_the_input() {
    let mut compute = ComputeBuilder::new(ComputeName::new("shift"));
    let x = compute.input(TensorName::new("x"), DType::I4, shape(&[3]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(5));
    let minus_one = compute.exprs().constant(-1);
    let index = vec![compute.exprs().add(i, minus_one)];
    let padding = Some(Scalar::int(DType::I4, -5).unwrap());
    compute.output(TensorName::new("out"), as_i32(TensorExpr::Load { tensor: x, index, padding }));
    let compute = Arc::new(compute.finish().unwrap());
    let (unstaged, nest) = open(&compute);
    let mut staged = unstaged.clone();
    let parts = staged.split(nest[0], vec![SplitFactor::new(2).unwrap()]).unwrap();
    staged.apply(Primitive::CacheRead { tensor: x, at: parts[0] }).unwrap();

    for schedule in [unstaged, staged] {
        let shifted = run(&lower(schedule), &[int4s(&[3])]).unwrap();
        assert_eq!(ints(&shifted[0]), [-5, -8, -7, -6, -5]);
    }
}
