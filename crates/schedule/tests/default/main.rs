//! The default schedules: how each kind of stage is spread over blocks and
//! threads, and the edge cases that stay serial.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod banks;
mod conv;
mod matmul;
mod matmul_mma;
mod records;
mod sketches;
mod split_k;
mod trace_text;
mod warp_gemv;

/// Property tests run `default` cases, or `PROPTEST_CASES` when set, so a
/// longer run needs no code change (`ProptestConfig::with_cases` alone
/// ignores the variable).
fn cases(default: u32) -> proptest::prelude::ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|cases| cases.parse().ok())
        .unwrap_or(default);
    proptest::prelude::ProptestConfig::with_cases(cases)
}

use ptxc_core::{DType, Dim, Shape};
use ptxc_loop::{
    ArgKind, ComputeBuilder, ComputeDef, ComputeName, IterVarId, LaunchShape, ReduceOp, TensorExpr,
    TensorName, TieBreak, VarName, print_kernel,
};
use ptxc_schedule::default_schedule;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::golden;
use ptxc_testkit::softmax_sum::{Attention, AttentionInputs, attention, typed_attention};
use std::sync::Arc;

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `y = x` over `dims`, or one of `x`'s reductions over its last
/// `reduced` axes.
fn stage(dims: &[u64], reduced: usize, reduction: Option<Reduction>) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("stage"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(dims));
    let kept = dims.len() - reduced;
    let mut index = Vec::new();
    let mut axes = Vec::new();
    for (position, &extent) in dims.iter().enumerate() {
        let name = VarName::new(format!("a{position}"));
        if position < kept {
            index.push(compute.spatial(name, Dim::new(extent)).1);
        } else {
            let (axis, var) = compute.reduce_axis(name, Dim::new(extent));
            index.push(var);
            axes.push(axis);
        }
    }
    let read = TensorExpr::load(x, index);
    let expr = match reduction {
        Some(reduce) => reduce(&axes, read),
        None => read,
    };
    compute.output(TensorName::new("y"), expr);
    Arc::new(compute.finish().unwrap())
}

/// A reduction of a body over the given axes.
type Reduction = fn(&[IterVarId], TensorExpr) -> TensorExpr;

fn sum(axes: &[IterVarId], body: TensorExpr) -> TensorExpr {
    TensorExpr::Reduce { op: ReduceOp::Sum, axes: axes.to_vec(), body: Box::new(body) }
}

fn argmax(axes: &[IterVarId], body: TensorExpr) -> TensorExpr {
    TensorExpr::ArgReduce {
        kind: ArgKind::Max,
        tie: TieBreak::First,
        axis: axes[0],
        body: Box::new(body),
    }
}

/// The printed default schedule of `compute` and its launch.
fn scheduled(compute: Arc<ComputeDef>) -> (String, LaunchShape) {
    let target = preset(SmVersion::SM_89).unwrap();
    let schedule = default_schedule(compute, &target).unwrap();
    let kernel = schedule.lower();
    (print_kernel(&kernel), kernel.launch())
}

fn launch_dims(launch: LaunchShape) -> ([u32; 3], [u32; 3]) {
    (
        launch.grid.map(ptxc_target::BlockCount::get),
        launch.block.map(ptxc_target::ThreadsPerBlock::get),
    )
}

#[test]
fn an_elementwise_stage_fills_blocks_of_256_threads() {
    let (text, launch) = scheduled(stage(&[4, 300], 0, None));

    assert_eq!(launch_dims(launch), ([5, 1, 1], [256, 1, 1]));
    golden::check("elementwise.txt", &text).unwrap();
}

#[test]
fn a_small_output_uses_one_block_of_exactly_its_size() {
    let (_, launch) = scheduled(stage(&[3, 5], 0, None));

    assert_eq!(launch_dims(launch), ([1, 1, 1], [15, 1, 1]));
}

#[test]
fn a_reduction_gives_each_row_a_block_whose_threads_share_a_tree() {
    let (text, launch) = scheduled(stage(&[6, 2, 300], 2, Some(sum)));

    assert_eq!(launch_dims(launch), ([6, 1, 1], [256, 1, 1]));
    golden::check("reduction.txt", &text).unwrap();
}

#[test]
fn an_arg_reduction_shares_its_tree_too() {
    let (text, launch) = scheduled(stage(&[3, 40], 1, Some(argmax)));

    assert_eq!(launch_dims(launch), ([3, 1, 1], [40, 1, 1]));
    golden::check("arg_reduction.txt", &text).unwrap();
}

#[test]
fn empty_and_scalar_stages_stay_serial() {
    // Rows of 5 take a thread each; rows of 40, longer than a warp, a block each.
    let empty = [stage(&[0, 5], 1, Some(sum)), stage(&[0, 40], 1, Some(sum))];
    for compute in [vec![stage(&[0, 4], 0, None), stage(&[], 0, None)], empty.to_vec()].concat() {
        let (_, launch) = scheduled(compute);

        assert_eq!(launch_dims(launch), ([1, 1, 1], [1, 1, 1]));
    }
}

#[test]
fn a_reduction_no_longer_than_a_warp_gives_each_output_a_thread() {
    let (text, launch) = scheduled(stage(&[300, 32], 1, Some(sum)));
    let (_, longer) = scheduled(stage(&[300, 33], 1, Some(sum)));

    assert_eq!(launch_dims(launch), ([2, 1, 1], [256, 1, 1]));
    assert_eq!(launch_dims(longer), ([300, 1, 1], [33, 1, 1]));
    golden::check("short_reduction.txt", &text).unwrap();
}

/// `compute` with its input and output stored channels-last.
fn channels_last(compute: &Arc<ComputeDef>) -> Arc<ComputeDef> {
    let last = [ptxc_core::Layout::ChannelsLast];
    Arc::new((**compute).clone().with_layouts(&last, &last).unwrap())
}

#[test]
fn consecutive_threads_take_consecutive_channels_of_a_channels_last_output() {
    // A copy, and a sum of rows no longer than a warp, a thread per output:
    // the loop fused over the threads steps along the channels, axis 1,
    // innermost, as the output stores them.
    for compute in [stage(&[2, 8, 4, 5], 0, None), stage(&[2, 8, 4, 5, 3], 1, Some(sum))] {
        let (text, _) = scheduled(channels_last(&compute));

        assert!(text.contains("%a0_a2_a3_a1.1 = threadIdx.x"), "{text}");
    }
}

#[test]
fn an_empty_reduction_still_spreads_its_outputs_over_threads() {
    let (_, launch) = scheduled(stage(&[7, 0], 1, Some(sum)));

    assert_eq!(launch_dims(launch), ([1, 1, 1], [7, 1, 1]));
}

#[test]
fn a_softmax_sum_gives_each_row_a_thread_passing_over_the_keys_once() {
    let extents = Attention { rows: 300, keys: 7, depth: 3, width: 4 };
    let compute = attention(extents, true);

    let (text, launch) = scheduled(Arc::clone(&compute));

    assert_eq!(launch_dims(launch), ([2, 1, 1], [256, 1, 1]));
    let target = preset(SmVersion::SM_89).unwrap();
    let rules: Vec<&str> = ptxc_schedule::sketches(&compute, &target)
        .iter()
        .map(ptxc_schedule::Sketch::rule)
        .collect();
    assert_eq!(rules, ["thread_per_row"]);
    golden::check("softmax_sum.txt", &text).unwrap();
}

#[test]
fn half_precision_attention_whose_tiles_divide_it_takes_flash_attention() {
    let target = preset(SmVersion::SM_89).unwrap();
    let divided = Attention { rows: 128, keys: 96, depth: 64, width: 64 };
    let uneven = Attention { rows: 40, ..divided };
    let rules = |compute: &Arc<ComputeDef>| -> Vec<&str> {
        ptxc_schedule::sketches(compute, &target).iter().map(ptxc_schedule::Sketch::rule).collect()
    };
    let [half, odd, single] = [
        typed_attention(divided, true, DType::F16),
        typed_attention(uneven, true, DType::F16),
        typed_attention(divided, true, DType::F32),
    ];

    let sketch = ptxc_schedule::default_sketch(&half, &target);

    assert_eq!(sketch.rule(), "flash_attention");
    assert_eq!(sketch.default_point(&target), ptxc_schedule::Point::new(vec![4, 32, 2]));
    assert_eq!(rules(&half), ["flash_attention", "thread_per_row"]);
    assert_eq!(ptxc_schedule::default_sketch(&odd, &target).rule(), "thread_per_row");
    assert_eq!(rules(&single), ["thread_per_row"]);
    let (_, launch) = scheduled(half);
    assert_eq!(launch_dims(launch), ([2, 1, 1], [32, 4, 1]));
}

#[test]
fn every_point_of_flash_attention_computes_the_thread_per_row_result_or_is_rejected() {
    let target = preset(SmVersion::SM_89).unwrap();
    let extents = Attention { rows: 64, keys: 64, depth: 32, width: 16 };
    let compute = typed_attention(extents, false, DType::F16);
    let inputs = AttentionInputs::new(extents, None).typed_tensors(extents, DType::F16);
    let sketches = ptxc_schedule::sketches(&compute, &target);
    let [flash, per_row] = &sketches[..] else { panic!("{sketches:?}") };
    let halves = |schedule: &ptxc_loop::Schedule<ptxc_loop::Validated>| -> Vec<f32> {
        let outputs = ptxc_loop::run(&schedule.lower(), &inputs).unwrap();
        let ptxc_core::TensorData::F16(values) = outputs[0].data() else { panic!() };
        values.iter().map(|value| value.to_f32()).collect()
    };
    let expected = halves(&per_row.schedule(&per_row.default_point(&target), &target).unwrap());
    let mut ran = 0;
    for warps in [1, 2, 4] {
        for key_tile in [16, 32, 64] {
            for stages in [1, 2] {
                let point = ptxc_schedule::Point::new(vec![warps, key_tile, stages]);
                let Ok(schedule) = flash.schedule(&point, &target) else { continue };
                let actual = halves(&schedule);
                let close = actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() <= 4e-3);
                assert!(close, "{point}");
                ran += 1;
            }
        }
    }
    assert_eq!(ran, 18);
}
