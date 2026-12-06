//! The warp rule: a product of few rows whose right operand is stored depth
//! innermost, a warp per column, its lanes along the depth.

use crate::matmul::{Layout, PLAIN, product};
use ptxc_core::DType;
use ptxc_schedule::{Point, default_sketch, sketches};
use ptxc_target::{BlockCount, SmVersion, Target, ThreadsPerBlock, preset};
use std::sync::Arc;

const NT: Layout = Layout { b_transposed: true, ..PLAIN };

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

/// Whether the warp rule is among the sketches of `compute`.
fn takes(compute: &Arc<ptxc_loop::ComputeDef>) -> bool {
    sketches(compute, &target()).iter().any(|sketch| sketch.rule() == "warp_gemv")
}

#[test]
fn the_warp_rule_takes_transposed_products_of_few_rows_and_a_warp_s_depth() {
    assert!(takes(&product(DType::F32, [1, 16, 96, 32], NT)));
    assert!(!takes(&product(DType::F32, [1, 16, 96, 32], PLAIN)), "depth not innermost");
    assert!(!takes(&product(DType::F32, [1, 17, 96, 32], NT)), "too many rows");
    assert!(!takes(&product(DType::F32, [1, 16, 96, 31], NT)), "less than a warp's depth");
}

#[test]
fn blocks_of_warps_over_the_batch_and_columns_each_take_a_column_a_warp() {
    let compute = product(DType::F32, [2, 4, 96, 64], NT);
    let sketch = sketches(&compute, &target())
        .into_iter()
        .find(|sketch| sketch.rule() == "warp_gemv")
        .unwrap();

    let kernel = sketch.schedule(&Point::new(vec![8]), &target()).unwrap().lower();

    let launch = kernel.launch();
    assert_eq!(launch.block.map(ThreadsPerBlock::get), [32, 8, 1]);
    assert_eq!(launch.grid.map(BlockCount::get), [2 * 96 / 8, 1, 1]);
    assert_eq!(kernel.smem().get(), 0);
}

#[test]
fn a_transposed_product_of_up_to_four_rows_takes_the_warp_rule_by_default() {
    let rule = |rows| default_sketch(&product(DType::F32, [1, rows, 96, 64], NT), &target()).rule();

    assert_eq!(
        [rule(1), rule(4), rule(5), rule(16)],
        ["warp_gemv", "warp_gemv", "cuda_cores", "cuda_cores"]
    );
}
