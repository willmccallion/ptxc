//! The default schedules: how each kind of stage is spread over blocks and
//! threads, and the edge cases that stay serial.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod banks;
mod chains;
mod conv;
mod flash;
mod matmul;
mod matmul_mma;
mod records;
mod scaled_weights;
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

/// `y[row, e] = softmax sum over key of q[row] . k[key], v[key, e]` in f32,
/// its product's depth axis declared before its keys.
fn attention_depth_first([rows, keys, depth, width]: [u64; 4]) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("attention"));
    let q = compute.input(TensorName::new("q"), DType::F32, shape(&[rows, depth]));
    let k = compute.input(TensorName::new("k"), DType::F32, shape(&[keys, depth]));
    let v = compute.input(TensorName::new("v"), DType::F32, shape(&[keys, width]));
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(rows));
    let (_, element) = compute.spatial(VarName::new("e"), Dim::new(width));
    let (depth_axis, at) = compute.reduce_axis(VarName::new("d"), Dim::new(depth));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(keys));
    let product = TensorExpr::Binary(
        ptxc_loop::BinaryOp::Mul,
        Box::new(TensorExpr::load(q, vec![row, at])),
        Box::new(TensorExpr::load(k, vec![key, at])),
    );
    let logit =
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![depth_axis], body: Box::new(product) };
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(logit),
        value: Box::new(TensorExpr::load(v, vec![key, element])),
        visible: None,
    };
    compute.output(TensorName::new("y"), weighted);
    Arc::new(compute.finish().unwrap())
}

#[test]
fn a_thread_per_row_passes_over_the_keys_outside_the_product_however_its_axes_are_declared() {
    let (text, _) = scheduled(attention_depth_first([300, 7, 3, 4]));

    let (key, depth) = (text.find("for %key in 7"), text.find("for %d in 3"));
    assert!(key.zip(depth).is_some_and(|(key, depth)| key < depth), "{text}");
}

#[test]
fn bf16_attention_takes_flash_attention_on_bf16_tensor_cores() {
    let divided = Attention { rows: 128, keys: 96, depth: 64, width: 64 };

    let (text, _) = scheduled(typed_attention(divided, false, DType::Bf16));

    assert!(text.contains("mma.m16n8k16.bf16.f32("), "{text}");
    assert!(!text.contains("mma.m16n8k16.f16.f32("), "{text}");
}

#[test]
fn flash_attention_stages_q_once_and_holds_it_in_registers_across_its_keys() {
    let extents = Attention { rows: 64, keys: 64, depth: 64, width: 64 };

    let (text, _) = scheduled(typed_attention(extents, false, DType::F16));

    golden::check("flash_attention.txt", &text).unwrap();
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
    assert_eq!(rules(&half), ["flash_attention", "key_warps", "thread_per_row"]);
    assert_eq!(ptxc_schedule::default_sketch(&odd, &target).rule(), "key_warps");
    assert_eq!(rules(&single), ["key_warps", "thread_per_row"]);
    let (_, launch) = scheduled(half);
    assert_eq!(launch_dims(launch), ([2, 1, 1], [32, 4, 1]));
}

/// The rule and point `rows` rows of f32 attention over `keys` keys of
/// `size` elements take by default.
fn default_choice([rows, keys, size]: [u64; 3]) -> (&'static str, Vec<u64>) {
    let target = preset(SmVersion::SM_89).unwrap();
    let extents = Attention { rows, keys, depth: size, width: size };
    let sketch = ptxc_schedule::default_sketch(&attention(extents, false), &target);
    (sketch.rule(), sketch.default_point(&target).values().to_vec())
}

#[test]
fn few_rows_share_their_keys_between_warps_and_many_take_a_thread_each() {
    assert_eq!(default_choice([1, 64, 64]), ("key_warps", vec![32, 2]));
    assert_eq!(default_choice([33, 64, 64]), ("key_warps", vec![16, 2]));
    assert_eq!(default_choice([4096, 64, 64]), ("key_warps", vec![4, 2]));
    assert_eq!(default_choice([4097, 64, 64]).0, "thread_per_row");
    // Elements and depth shorter than a warp leave lanes idle.
    assert_eq!(default_choice([1, 64, 31]).0, "thread_per_row");
    assert_eq!(default_choice([1, 0, 64]).0, "thread_per_row");
}

#[test]
fn every_point_of_key_warps_computes_the_thread_per_row_result() {
    let target = preset(SmVersion::SM_89).unwrap();
    let extents = Attention { rows: 2, keys: 37, depth: 40, width: 33 };
    let compute = attention(extents, false);
    let inputs = AttentionInputs::new(extents, None).tensors(extents);
    let sketches = ptxc_schedule::sketches(&compute, &target);
    let [key_warps, per_row] = &sketches[..] else { panic!("{sketches:?}") };
    let floats = |kernel: &ptxc_loop::LoweredKernel| -> Vec<f32> {
        let outputs = ptxc_loop::run(kernel, &inputs).unwrap();
        let ptxc_core::TensorData::F32(values) = outputs[0].data() else { panic!() };
        values.clone()
    };
    let expected =
        floats(&per_row.sketched(&per_row.default_point(&target), &target).unwrap().kernel);
    for warps in [4, 8, 16, 32] {
        for key_tile in [1, 2, 4, 8] {
            let point = ptxc_schedule::Point::new(vec![warps, key_tile]);
            let actual = floats(&key_warps.sketched(&point, &target).unwrap().kernel);
            let close = actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() <= 1e-5);
            assert!(close, "{point}");
        }
    }
}

#[test]
fn every_point_of_flash_attention_computes_the_thread_per_row_result_or_is_rejected() {
    let target = preset(SmVersion::SM_89).unwrap();
    let extents = Attention { rows: 64, keys: 64, depth: 32, width: 16 };
    let compute = typed_attention(extents, false, DType::F16);
    let inputs = AttentionInputs::new(extents, None).half_tensors(extents);
    let sketches = ptxc_schedule::sketches(&compute, &target);
    let [flash, .., per_row] = &sketches[..] else { panic!("{sketches:?}") };
    let halves = |kernel: &ptxc_loop::LoweredKernel| -> Vec<f32> {
        let outputs = ptxc_loop::run(kernel, &inputs).unwrap();
        let ptxc_core::TensorData::F16(values) = outputs[0].data() else { panic!() };
        values.iter().map(|value| value.to_f32()).collect()
    };
    let expected =
        halves(&per_row.sketched(&per_row.default_point(&target), &target).unwrap().kernel);
    let mut ran = 0;
    for warps in [1, 2, 4] {
        for key_tile in [16, 32, 64] {
            for stages in [1, 2] {
                let point = ptxc_schedule::Point::new(vec![warps, key_tile, stages]);
                let Ok(sketched) = flash.sketched(&point, &target) else { continue };
                let actual = halves(&sketched.kernel);
                let close = actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() <= 4e-3);
                assert!(close, "{point}");
                ran += 1;
            }
        }
    }
    assert_eq!(ran, 18);
}
