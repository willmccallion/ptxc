//! Products by weights each times its block's or column's scale: tiled as
//! products by the weights alone are, the scales applied as a tile is
//! filled, and exactly what the serial schedule computes.

use crate::matmul::tiled_and_serial;
use proptest::prelude::*;
use proptest::sample::select;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ReduceOp, Scalar, TensorExpr, TensorName,
    TileOrder, VarName, print_kernel, print_schedule,
};
use ptxc_schedule::{default_schedule, default_sketch};
use ptxc_target::{SmVersion, Target, preset};
use ptxc_testkit::scaled_weights::{ScaledProduct, Scales};
use ptxc_testkit::tensorized::exact_inputs;
use std::sync::Arc;

const INT4: ScaledProduct = ScaledProduct {
    float: DType::Bf16,
    weights: DType::I4,
    extents: [70, 45, 64],
    order: TileOrder::Transposed,
    scales: Scales::Blocks(32),
};

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

/// Whether each load of the scales in `kernel` is in a fill, which computes
/// the elements it stores.
fn scales_are_read_by_fills(kernel: &str) -> bool {
    let multiplies = |line: &&str| line.contains("fma(") || line.contains("= mma");
    kernel.contains("%s[") && !kernel.lines().filter(multiplies).any(|line| line.contains("%s["))
}

#[test]
fn a_bf16_product_by_scaled_int4_weights_runs_on_tensor_cores() {
    let compute = INT4.compute();

    let schedule = default_schedule(compute.clone(), &target()).unwrap();
    let steps = print_schedule(&schedule);
    let kernel = schedule.lower();

    assert!(kernel.multiplies_on_tensor_cores());
    assert_eq!(steps.matches("widen ").count(), 1, "{steps}");
    // Four stages of both 64 by 32 bf16 slices.
    assert_eq!(kernel.smem().get(), 4 * 2 * 64 * 32 * 2);
    assert!(scales_are_read_by_fills(&print_kernel(&kernel)), "{}", print_kernel(&kernel));
    let [tiled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));
    assert_eq!(tiled, serial);
}

#[test]
fn an_f32_product_by_scaled_weights_scales_them_once_as_it_fills_its_tiles() {
    for order in [TileOrder::Transposed, TileOrder::RowMajor] {
        let compute = ScaledProduct { float: DType::F32, order, ..INT4 }.compute();

        let schedule = default_schedule(compute.clone(), &target()).unwrap();
        let steps = print_schedule(&schedule);
        let kernel = print_kernel(&schedule.lower());

        assert_eq!(default_sketch(&compute, &target()).rule(), "cuda_cores");
        assert!(steps.contains("widen b"), "{steps}");
        assert!(!steps.contains("widen a"), "{steps}");
        assert!(scales_are_read_by_fills(&kernel), "{kernel}");
    }
}

#[test]
fn a_row_by_scaled_weights_stored_depth_innermost_takes_a_warp_for_each_column() {
    let compute = ScaledProduct { extents: [1, 96, 64], ..INT4 }.compute();

    assert_eq!(default_sketch(&compute, &target()).rule(), "warp_gemv");
}

#[test]
fn a_product_by_scaled_floats_is_not_tiled_as_one_by_the_floats_alone() {
    // No tile may hold them scaled, so none is staged.
    let compute = ScaledProduct { weights: DType::Bf16, ..INT4 }.compute();

    let schedule = default_schedule(compute.clone(), &target()).unwrap();

    assert!(schedule.loops().caches().is_empty(), "{}", print_schedule(&schedule));
    let [scheduled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));
    assert_eq!(scheduled, serial);
}

/// `out[i, j] = sum over k of a[i, k] * read(b[j, k])`, `a` in f32 and `b` in
/// `i8`, each weight cast to f32 for `read`.
fn product_reading(read: impl FnOnce(TensorExpr) -> TensorExpr) -> Arc<ComputeDef> {
    let [rows, columns, depth] = [70, 45, 40].map(Dim::new);
    let shape = |dims: [Dim; 2]| Shape::new(dims.to_vec()).unwrap();
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape([rows, depth]));
    let weights = compute.input(TensorName::new("b"), DType::I8, shape([columns, depth]));
    let (_, i) = compute.spatial(VarName::new("i"), rows);
    let (_, j) = compute.spatial(VarName::new("j"), columns);
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), depth);
    let weight = Box::new(TensorExpr::load(weights, vec![j, k]));
    let weight = TensorExpr::Cast { to: DType::F32, overflow: Overflow::Saturate, value: weight };
    let left = Box::new(TensorExpr::load(lhs, vec![i, k]));
    let body = Box::new(TensorExpr::Binary(BinaryOp::Mul, left, Box::new(read(weight))));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

#[test]
fn weights_only_cast_to_f32_stay_as_small_as_they_are_in_their_tile() {
    let compute = product_reading(|weight| weight);

    let schedule = default_schedule(Arc::clone(&compute), &target()).unwrap();

    assert_eq!(default_sketch(&compute, &target()).rule(), "cuda_cores");
    assert_eq!(schedule.loops().caches().len(), 2);
    assert!(!print_schedule(&schedule).contains("widen"), "{}", print_schedule(&schedule));
}

#[test]
fn a_product_by_weights_plus_one_is_not_tiled_as_one_by_the_weights() {
    // No tile may hold the sum, which is 1 where its weight is 0.
    let compute = product_reading(|weight| {
        let one = Box::new(TensorExpr::Const(Scalar::one(DType::F32)));
        TensorExpr::Binary(BinaryOp::Add, Box::new(weight), one)
    });

    let schedule = default_schedule(Arc::clone(&compute), &target()).unwrap();

    assert!(schedule.loops().caches().is_empty(), "{}", print_schedule(&schedule));
    let [scheduled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));
    assert_eq!(scheduled, serial);
}

proptest! {
    #![proptest_config(crate::cases(32))]

    #[test]
    fn a_product_by_scaled_weights_matches_the_serial_schedule_exactly(
        float in select(vec![DType::Bf16, DType::F16, DType::F32]),
        weights in select(vec![DType::I4, DType::I8]),
        extents in [1_u64..=40, 1_u64..=40, 1_u64..=70],
        order in select(vec![TileOrder::Transposed, TileOrder::RowMajor]),
        scales in select(vec![Scales::Blocks(32), Scales::Blocks(5), Scales::Columns]),
    ) {
        let compute = ScaledProduct { float, weights, extents, order, scales }.compute();

        let [tiled, serial] = tiled_and_serial(&compute, &exact_inputs(&compute));

        prop_assert_eq!(tiled, serial);
    }
}
