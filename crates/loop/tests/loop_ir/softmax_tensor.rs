//! Softmax sums tensorized as FlashAttention-2 computes them (D115): run on
//! the loop interpreter against a direct f64 softmax, and the nests
//! validation refuses.

use crate::lower::lower;
use crate::softmax_lower::expected;
use ptxc_core::{DType, Idx};
use ptxc_loop::{
    ComputeDef, LoopId, Open, Primitive, Schedule, ScheduleError, SoftmaxSumError, TensorParamId,
    ThreadAxis, run,
};
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::golden;
use ptxc_testkit::softmax_sum::{
    Attention, AttentionInputs, FlashNest, Keys, at_key_steps, flash, flash_nest, keyed_attention,
    tensorize, typed_attention,
};
use std::sync::Arc;

const EXTENTS: Attention = Attention { rows: 32, keys: 48, depth: 32, width: 16 };

/// Fails unless `actual` is `expected` within the rounding of the
/// probabilities to f16, NaN where it is NaN.
fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (position, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let actual = f64::from(actual);
        let close =
            if expected.is_nan() { actual.is_nan() } else { (actual - expected).abs() <= 4e-3 };
        assert!(close, "element {position}: {actual} against {expected}");
    }
}

fn halves(output: &ptxc_core::HostTensor) -> Vec<f32> {
    let ptxc_core::TensorData::F16(values) = output.data() else { panic!("{:?}", output.dtype()) };
    values.iter().map(|value| value.to_f32()).collect()
}

#[test]
fn a_warp_per_16_rows_computes_the_softmax_sum_on_tensor_cores() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let inputs = AttentionInputs::new(EXTENTS, None);

    let kernel = lower(flash(&compute, at_key_steps));
    let outputs = run(&kernel, &inputs.half_tensors(EXTENTS)).unwrap();

    assert_close(&halves(&outputs[0]), &expected(&inputs, EXTENTS));
}

#[test]
fn hidden_keys_weigh_nothing_on_tensor_cores_and_a_row_hiding_every_key_is_nan() {
    let compute = typed_attention(EXTENTS, true, DType::F16);
    let hidden: Vec<bool> = (0..EXTENTS.rows)
        .flat_map(|row| (0..EXTENTS.keys).map(move |key| row == 5 || (key < 20 && key != row)))
        .collect();
    let inputs = AttentionInputs::new(EXTENTS, Some(hidden));

    let kernel = lower(flash(&compute, at_key_steps));
    let outputs = run(&kernel, &inputs.half_tensors(EXTENTS)).unwrap();

    let expected = expected(&inputs, EXTENTS);
    assert!(expected.iter().any(|value| value.is_nan()));
    assert_close(&halves(&outputs[0]), &expected);
}

#[test]
fn queries_and_keys_staged_at_the_depth_steps_compute_the_softmax_sum() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let inputs = AttentionInputs::new(EXTENTS, None);
    let at_depth_steps = |nest: &FlashNest| [nest.depth_steps, nest.depth_steps, nest.key_steps];

    let kernel = lower(flash(&compute, at_depth_steps));
    let outputs = run(&kernel, &inputs.half_tensors(EXTENTS)).unwrap();

    assert_close(&halves(&outputs[0]), &expected(&inputs, EXTENTS));
}

/// The error validating `schedule` gives.
fn refusal(schedule: Schedule<Open>) -> ScheduleError {
    schedule.validate(&preset(SmVersion::SM_89).unwrap()).unwrap_err()
}

#[test]
fn a_tile_that_does_not_divide_the_keys_is_refused() {
    let uneven = Attention { keys: 40, ..EXTENTS };
    let compute = typed_attention(uneven, false, DType::F16);

    assert_eq!(refusal(flash(&compute, at_key_steps)), SoftmaxSumError::Guarded.into());
}

#[test]
fn f32_operands_on_an_f16_tensor_core_tile_are_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F32);

    assert_eq!(refusal(flash(&compute, at_key_steps)), SoftmaxSumError::NotTensorizable.into());
}

#[test]
fn values_staged_inside_the_key_steps_are_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let inside = |nest: &FlashNest| [nest.key_steps, nest.key_steps, nest.depth_steps];

    assert_eq!(refusal(flash(&compute, inside)), SoftmaxSumError::StagedInside.into());
}

#[test]
fn queries_staged_at_an_element_step_are_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let around_values = |nest: &FlashNest| [nest.element_steps, nest.key_steps, nest.key_steps];

    assert_eq!(refusal(flash(&compute, around_values)), SoftmaxSumError::StagedInside.into());
}

#[test]
fn an_unstaged_operand_is_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let (mut schedule, nest) = flash_nest(&compute);
    let bind = Primitive::Bind { loop_: nest.warps, axis: ThreadAxis::ThreadY };
    schedule.apply(bind).unwrap();
    schedule.apply(tensorize(&nest)).unwrap();

    assert_eq!(refusal(schedule), SoftmaxSumError::Unstaged.into());
}

#[test]
fn serial_rows_outside_the_tile_are_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let (mut schedule, nest) = flash_nest(&compute);
    for (tensor, at) in at_key_steps(&nest).into_iter().enumerate() {
        let cache = Primitive::CacheRead { tensor: TensorParamId::new(tensor), at };
        schedule.apply(cache).unwrap();
    }
    schedule.apply(tensorize(&nest)).unwrap();
    let name = schedule.loops().loops()[nest.warps].name.clone();

    assert_eq!(refusal(schedule), SoftmaxSumError::SerialRows(name).into());
}

/// The nest with its warps bound and Q, K and V staged at the key steps,
/// reordered by `order`, then tensorized.
fn reordered(
    compute: &Arc<ComputeDef>,
    order: impl Fn(&FlashNest) -> Vec<LoopId>,
) -> Schedule<Open> {
    let (mut schedule, nest) = flash_nest(compute);
    schedule.apply(Primitive::Reorder { order: order(&nest) }).unwrap();
    let bind = Primitive::Bind { loop_: nest.warps, axis: ThreadAxis::ThreadY };
    schedule.apply(bind).unwrap();
    for (tensor, at) in at_key_steps(&nest).into_iter().enumerate() {
        let cache = Primitive::CacheRead { tensor: TensorParamId::new(tensor), at };
        schedule.apply(cache).unwrap();
    }
    schedule.apply(tensorize(&nest)).unwrap();
    schedule
}

#[test]
fn a_tile_not_innermost_is_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let schedule = reordered(&compute, |nest| vec![nest.elements, nest.element_steps]);

    assert_eq!(refusal(schedule), SoftmaxSumError::TileNotInnermost.into());
}

#[test]
fn a_depth_step_innermost_is_refused() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let schedule = reordered(&compute, |nest| vec![nest.depth, nest.depth_steps]);

    assert_eq!(refusal(schedule), SoftmaxSumError::Depth(ptxc_loop::VarName::new("d.0")).into());
}

#[test]
fn a_warp_skips_the_keys_past_its_rows_and_masks_the_diagonal() {
    for past in [0, 8] {
        a_warp_skips_the_keys_past_its_rows_after(past);
    }
}

/// Causal attention after `past` keys: a warp's rows straddle a step of
/// keys unless `past` is a multiple of 16.
fn a_warp_skips_the_keys_past_its_rows_after(past: u64) {
    let extents = Attention { keys: 48, ..EXTENTS };
    let compute = keyed_attention(extents, (false, Keys::UpToRow { past }), DType::F16);
    let inputs = AttentionInputs::new(extents, None);
    let hidden =
        (0..extents.rows).flat_map(|row| (0..extents.keys).map(move |key| key > row + past));
    let reference = AttentionInputs { hidden: Some(hidden.collect()), ..inputs.clone() };

    let kernel = lower(flash(&compute, at_key_steps));
    let outputs = run(&kernel, &inputs.half_tensors(extents)).unwrap();

    assert_close(&halves(&outputs[0]), &expected(&reference, extents));
    let unlimited = lower(flash(&typed_attention(extents, false, DType::F16), at_key_steps));
    let branches =
        |kernel: &ptxc_loop::LoweredKernel| ptxc_loop::print_kernel(kernel).matches("if ").count();
    // A warp's skip of its hidden keys, and the block's of their copies.
    assert_eq!(branches(&kernel), branches(&unlimited) + 2, "the skips of hidden keys");
}

/// The flash nest with its steps of 16 keys split into blocks of `steps`,
/// Q, K and V staged at each block and its steps unrolled, so they share
/// one online-softmax update (D136).
fn blocked(compute: &Arc<ComputeDef>, steps: u64) -> Schedule<Open> {
    let (mut schedule, nest) = flash_nest(compute);
    let factor = ptxc_loop::SplitFactor::new(steps).unwrap();
    let parts = schedule.split(nest.key_steps, vec![factor]).unwrap();
    let [blocks, block] = [parts[0], parts[1]];
    let order = vec![
        nest.warps,
        blocks,
        block,
        nest.depth_steps,
        nest.element_steps,
        nest.rows,
        nest.elements,
        nest.keys,
        nest.depth,
    ];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    schedule.apply(Primitive::Bind { loop_: nest.warps, axis: ThreadAxis::ThreadY }).unwrap();
    for tensor in 0..3 {
        let tensor = TensorParamId::new(tensor);
        schedule.apply(Primitive::CacheRead { tensor, at: blocks }).unwrap();
    }
    for loop_ in [block, nest.depth_steps, nest.element_steps] {
        schedule.apply(Primitive::Unroll { loop_ }).unwrap();
    }
    schedule.apply(tensorize(&nest)).unwrap();
    schedule
}

#[test]
fn an_unrolled_step_of_keys_updates_the_softmax_once_for_all_its_keys() {
    let extents = Attention { keys: 64, ..EXTENTS };
    let compute = typed_attention(extents, false, DType::F16);
    let inputs = AttentionInputs::new(extents, None);

    let kernel = lower(blocked(&compute, 2));
    let outputs = run(&kernel, &inputs.half_tensors(extents)).unwrap();

    assert_close(&halves(&outputs[0]), &expected(&inputs, extents));
    // Two steps' two 16 by 8 score tiles each.
    let text = ptxc_loop::print_kernel(&kernel);
    assert!(text.contains("alloc %scores: f32[512] fragment<16x8>"), "{text}");
}

#[test]
fn a_block_of_keys_across_the_diagonal_masks_each_hidden_key() {
    let extents = Attention { keys: 64, ..EXTENTS };
    let compute = keyed_attention(extents, (false, Keys::UpToRow { past: 8 }), DType::F16);
    let inputs = AttentionInputs::new(extents, None);
    let hidden = (0..extents.rows).flat_map(|row| (0..extents.keys).map(move |key| key > row + 8));
    let reference = AttentionInputs { hidden: Some(hidden.collect()), ..inputs.clone() };

    let kernel = lower(blocked(&compute, 2));
    let outputs = run(&kernel, &inputs.half_tensors(extents)).unwrap();

    assert_close(&halves(&outputs[0]), &expected(&reference, extents));
    let text = ptxc_loop::print_kernel(&kernel);
    golden::check("lower/causal_flash_blocks.txt", &text).unwrap();
}

#[test]
fn a_block_skips_the_copies_of_the_keys_its_own_rows_do_not_see() {
    // Two blocks of one warp: each block's guard reads its own rows, so the
    // first skips the second step of 16 keys that only the second sees.
    let extents = Attention { rows: 32, keys: 32, depth: 32, width: 16 };
    let compute = keyed_attention(extents, (false, Keys::UpToRow { past: 0 }), DType::F16);
    let (mut schedule, nest) = flash_nest(&compute);
    let split = vec![ptxc_loop::SplitFactor::new(1).unwrap()];
    let parts = schedule.split(nest.warps, split).unwrap();
    for (loop_, axis) in [(parts[0], ThreadAxis::BlockX), (parts[1], ThreadAxis::ThreadY)] {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    for tensor in 0..3 {
        let at = nest.key_steps;
        schedule.apply(Primitive::CacheRead { tensor: TensorParamId::new(tensor), at }).unwrap();
    }
    schedule.apply(ptxc_testkit::softmax_sum::tensorize(&nest)).unwrap();

    let printed = ptxc_loop::print_kernel(&lower(schedule));

    let guard = printed.lines().find(|line| line.contains("if %key.0 * 16 <"));
    assert_eq!(guard.map(str::trim), Some("if %key.0 * 16 < %row.0.0 * 16 + 16 {"), "{printed}");
}

#[test]
fn a_softmax_sum_s_output_is_not_staged() {
    let compute = typed_attention(EXTENTS, false, DType::F16);
    let mut schedule = flash(&compute, at_key_steps);
    schedule.apply(Primitive::StageOutput).unwrap();

    assert_eq!(refusal(schedule), ptxc_loop::StagingError::Softmax.into());
}
