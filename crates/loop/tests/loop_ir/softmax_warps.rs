//! Softmax sums whose keys a block's warps share (D162): run on the loop
//! interpreter against a direct f64 softmax, and the nests refused.

use crate::compute_build::shape;
use crate::interp::{floats, target};
use crate::softmax_lower::{assert_close, causal_hiding, expected, run_schedule};
use proptest::prelude::Strategy;
use ptxc_core::{DType, Dim, HostTensor};
use ptxc_loop::{
    ComputeBuilder, ComputeDef, ComputeName, LoopId, Open, Primitive, Schedule, ScheduleError,
    SoftmaxSumError, SplitFactor, TensorExpr, TensorName, ThreadAxis, VarName, run,
};
use ptxc_testkit::golden;
use ptxc_testkit::softmax_sum::{
    Attention as Extents, AttentionInputs, Keys, attention, keyed_attention,
};
use std::sync::Arc;

/// The nest's loops, by role.
struct Nest {
    row: LoopId,
    key_step: LoopId,
    warp: LoopId,
    depth_step: LoopId,
    depth_lane: LoopId,
    element_step: LoopId,
    element_lane: LoopId,
}

fn split(schedule: &mut Schedule<Open>, loop_: LoopId, factor: u64) -> [LoopId; 2] {
    split_by(schedule, loop_, &[factor]).try_into().unwrap()
}

fn split_by(schedule: &mut Schedule<Open>, loop_: LoopId, factors: &[u64]) -> Vec<LoopId> {
    let factors = factors.iter().map(|&factor| SplitFactor::new(factor).unwrap());
    schedule.split(loop_, factors.collect()).unwrap()
}

fn bind(
    schedule: &mut Schedule<Open>,
    loop_: LoopId,
    axis: ThreadAxis,
) -> Result<(), ScheduleError> {
    schedule.apply(Primitive::Bind { loop_, axis })
}

/// `compute`'s nest split for `warps` warps, nothing bound: the row, steps
/// of a key a warp, then steps of 32 of the depth and of 32 elements.
fn open(compute: &Arc<ComputeDef>, warps: u64) -> (Schedule<Open>, Nest) {
    let mut schedule = Schedule::new(Arc::clone(compute));
    let [row, element, key, depth]: [LoopId; 4] = schedule.loops().nest().try_into().unwrap();
    let [key_step, warp] = split(&mut schedule, key, warps);
    let [depth_step, depth_lane] = split(&mut schedule, depth, 32);
    let [element_step, element_lane] = split(&mut schedule, element, 32);
    let order = vec![row, key_step, warp, depth_step, depth_lane, element_step, element_lane];
    schedule.apply(Primitive::Reorder { order }).unwrap();
    let nest = Nest { row, key_step, warp, depth_step, depth_lane, element_step, element_lane };
    (schedule, nest)
}

/// The nest with the keys on `warps` warps and the depth and elements on
/// their lanes.
fn shared(compute: &Arc<ComputeDef>, warps: u64) -> (Schedule<Open>, Nest) {
    let (mut schedule, nest) = open(compute, warps);
    for (loop_, axis) in [
        (nest.warp, ThreadAxis::ThreadY),
        (nest.depth_lane, ThreadAxis::ThreadX),
        (nest.element_lane, ThreadAxis::ThreadX),
    ] {
        bind(&mut schedule, loop_, axis).unwrap();
    }
    (schedule, nest)
}

/// As `shared`, each warp taking tiles of `tile` keys at a step.
fn tiled(compute: &Arc<ComputeDef>, warps: u64, tile: u64) -> Schedule<Open> {
    let (mut schedule, nest) = shared(compute, warps);
    let [_, tile] = split(&mut schedule, nest.key_step, tile);
    schedule.apply(Primitive::Unroll { loop_: tile }).unwrap();
    schedule
}

/// As `tiled`, a lane taking runs of `run` elements of the depth and of the
/// values, which it holds in registers with the keys', and the whole of its
/// query held once outside the keys, in a key loop of one iteration.
fn held(compute: &Arc<ComputeDef>, [warps, tile, run]: [u64; 3]) -> Schedule<Open> {
    let mut schedule = Schedule::new(Arc::clone(compute));
    let [row, element, key, depth]: [LoopId; 4] = schedule.loops().nest().try_into().unwrap();
    let keys = compute.iter_vars().iter().map(|axis| axis.extent.get()).nth(2).unwrap();
    let steps = keys.div_ceil(warps).div_ceil(tile);
    let keys = split_by(&mut schedule, key, &[steps, tile, warps]);
    let depths = split_by(&mut schedule, depth, &[32, run]);
    let elements = split_by(&mut schedule, element, &[32, run]);
    let order = [&[row], &keys[..], &depths, &elements].concat();
    schedule.apply(Primitive::Reorder { order }).unwrap();
    for (loop_, axis) in [
        (keys[3], ThreadAxis::ThreadY),
        (depths[1], ThreadAxis::ThreadX),
        (elements[1], ThreadAxis::ThreadX),
    ] {
        bind(&mut schedule, loop_, axis).unwrap();
    }
    for loop_ in [keys[2], depths[0], depths[2], elements[0], elements[2]] {
        schedule.apply(Primitive::Unroll { loop_ }).unwrap();
    }
    let inputs = compute.inputs().iter_enumerated().map(|(tensor, _)| tensor);
    for (tensor, at) in inputs.zip([keys[0], depths[0], elements[0]]) {
        schedule.apply(Primitive::CacheLocal { tensor, at }).unwrap();
    }
    schedule
}

/// Fails unless `schedule`, of `attention` over `extents`, computes the f64
/// softmax sum.
fn check(schedule: Schedule<Open>, inputs: &AttentionInputs, extents: Extents) {
    let actual = run_schedule(schedule, inputs, extents);

    assert_close(&actual, &expected(inputs, extents));
}

const EXTENTS: Extents = Extents { rows: 2, keys: 8, depth: 64, width: 64 };

#[test]
fn warps_sharing_the_keys_compute_the_softmax_sum() {
    let compute = attention(EXTENTS, false);
    let mut schedule = tiled(&compute, 2, 2);
    let row = schedule.loops().nest()[0];
    bind(&mut schedule, row, ThreadAxis::BlockX).unwrap();
    let kernel = schedule.clone().validate(&target()).unwrap().lower();

    check(schedule, &AttentionInputs::new(EXTENTS, None), EXTENTS);

    golden::check("lower/softmax_warps.txt", &ptxc_loop::print_kernel(&kernel)).unwrap();
}

#[test]
fn lanes_hold_runs_of_the_keys_and_values_and_their_query_across_the_keys() {
    let extents = Extents { rows: 1, keys: 8, depth: 128, width: 128 };
    let schedule = held(&attention(extents, false), [2, 2, 4]);
    let kernel = schedule.clone().validate(&target()).unwrap().lower();

    check(schedule, &AttentionInputs::new(extents, None), extents);

    golden::check("lower/softmax_warps_held.txt", &ptxc_loop::print_kernel(&kernel)).unwrap();
}

#[test]
fn a_thread_per_row_holds_the_values_of_a_key() {
    let compute = attention(EXTENTS, false);
    let values = compute.inputs().iter_enumerated().nth(2).unwrap().0;
    let mut schedule = Schedule::new(compute);
    let [row, element, key, depth]: [LoopId; 4] = schedule.loops().nest().try_into().unwrap();
    schedule.apply(Primitive::Reorder { order: vec![row, key, depth, element] }).unwrap();
    schedule.apply(Primitive::CacheLocal { tensor: values, at: key }).unwrap();

    check(schedule, &AttentionInputs::new(EXTENTS, None), EXTENTS);
}

/// The guard an uneven split puts on the keys reads only their loops, so it
/// is checked once around each nest inside them.
#[test]
fn keys_split_unevenly_are_guarded_outside_the_nests_inside_them() {
    let extents = Extents { rows: 1, keys: 7, depth: 32, width: 64 };
    let schedule = tiled(&attention(extents, false), 2, 2);
    let kernel = schedule.clone().validate(&target()).unwrap().lower();

    check(schedule, &AttentionInputs::new(extents, None), extents);

    golden::check("lower/softmax_warps_uneven_keys.txt", &ptxc_loop::print_kernel(&kernel))
        .unwrap();
}

#[test]
fn a_row_loop_inside_the_keys_keeps_partials_for_every_row() {
    let compute = attention(EXTENTS, false);
    let (mut schedule, nest) = shared(&compute, 2);
    let order = vec![nest.key_step, nest.warp, nest.row];
    schedule.apply(Primitive::Reorder { order }).unwrap();

    check(schedule, &AttentionInputs::new(EXTENTS, None), EXTENTS);
}

#[test]
fn rows_run_one_after_another_outside_the_keys_reuse_the_warps_shared_memory() {
    let compute = attention(EXTENTS, false);

    check(shared(&compute, 4).0, &AttentionInputs::new(EXTENTS, None), EXTENTS);
}

#[test]
fn warps_whose_keys_are_all_hidden_leave_the_others_sums_alone() {
    let extents = Extents { rows: 3, keys: 4, depth: 32, width: 32 };
    let compute = attention(extents, true);
    let hidden = vec![
        true, true, false, true, // only the third warp sees a key
        false, true, true, true, // only the first does
        true, true, true, true, // none does, so the row is NaN
    ];
    let (schedule, _) = shared(&compute, 4);

    check(schedule, &AttentionInputs::new(extents, Some(hidden)), extents);
}

#[test]
fn each_row_of_a_limited_softmax_sum_sees_its_keys_from_every_warp() {
    let extents = Extents { rows: 6, keys: 6, depth: 32, width: 32 };
    let compute = keyed_attention(extents, (false, Keys::UpToRow { past: 0 }), DType::F32);
    let inputs = AttentionInputs::new(extents, None);
    let reference = AttentionInputs { hidden: Some(causal_hiding(extents)), ..inputs.clone() };
    let (outside, _) = shared(&compute, 4);
    let (mut inside, nest) = shared(&compute, 4);
    let order = vec![nest.key_step, nest.warp, nest.row];
    inside.apply(Primitive::Reorder { order }).unwrap();

    for schedule in [outside, inside, tiled(&compute, 2, 2)] {
        let actual = run_schedule(schedule, &inputs, extents);

        assert_close(&actual, &expected(&reference, extents));
    }
}

/// `inputs` with a count of the keys filled, and the same with the keys
/// past it hidden, which the reference reads.
fn filled(
    inputs: &AttentionInputs,
    extents: Extents,
    count: u64,
) -> (Vec<HostTensor>, AttentionInputs) {
    let hidden = (0..extents.rows).flat_map(|_| (0..extents.keys).map(|key| key >= count));
    let reference = AttentionInputs { hidden: Some(hidden.collect()), ..inputs.clone() };
    let mut tensors = inputs.tensors(extents);
    tensors.push(HostTensor::vector(vec![i64::try_from(count).unwrap()].into()));
    (tensors, reference)
}

#[test]
fn a_limit_loaded_at_run_time_hides_the_keys_past_it_on_any_nest() {
    let extents = Extents { rows: 2, keys: 13, depth: 32, width: 32 };
    let compute = keyed_attention(extents, (false, Keys::Filled), DType::F32);
    let inputs = AttentionInputs::new(extents, None);
    let (mut inside, nest) = shared(&compute, 4);
    let order = vec![nest.key_step, nest.warp, nest.row];
    inside.apply(Primitive::Reorder { order }).unwrap();
    let nests = [Schedule::new(Arc::clone(&compute)), inside, tiled(&compute, 2, 3)];

    for schedule in nests {
        let kernel = schedule.validate(&target()).unwrap().lower();
        for count in [0, 1, 5, 12, 13] {
            let (tensors, reference) = filled(&inputs, extents, count);

            let actual = run(&kernel, &tensors).unwrap();

            assert_close(&floats(&actual[0]), &expected(&reference, extents));
        }
    }
}

#[test]
fn a_limit_loaded_inside_the_keys_is_refused() {
    let mut compute = ComputeBuilder::new(ComputeName::new("inside"));
    let value = compute.input(TensorName::new("v"), DType::F32, shape(&[4]));
    let filled = compute.input(TensorName::new("filled"), DType::I64, shape(&[3]));
    let (_, row) = compute.spatial(VarName::new("row"), Dim::new(3));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(4));
    let last = compute.loaded_index(VarName::new("last"), filled, vec![row]);
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(TensorExpr::load(value, vec![key])),
        value: Box::new(TensorExpr::load(value, vec![key])),
        visible: Some(last),
    };
    compute.output(TensorName::new("y"), weighted);
    let compute = Arc::new(compute.finish().unwrap());
    let outside = Schedule::new(Arc::clone(&compute));
    let mut inside = Schedule::new(compute);
    let [row, key]: [LoopId; 2] = inside.loops().nest().try_into().unwrap();
    inside.apply(Primitive::Reorder { order: vec![key, row] }).unwrap();

    assert!(outside.validate(&target()).is_ok());
    assert_eq!(refusal(inside), SoftmaxSumError::Gather.into());
}

proptest::proptest! {
    #![proptest_config(crate::cases(48))]

    /// Any extents over any warps and key tiles, the splits uneven or not, compute the
    /// f64 softmax sum.
    #[test]
    fn any_extents_over_any_warps_compute_the_softmax_sum(
        extents in (1_u64..=3, 1_u64..=9, 1_u64..=70, 1_u64..=70)
            .prop_map(|(rows, keys, depth, width)| Extents { rows, keys, depth, width }),
        warps in 1_u64..=5,
        tile in 1_u64..=3,
    ) {
        let compute = attention(extents, false);

        check(tiled(&compute, warps, tile), &AttentionInputs::new(extents, None), extents);
    }

    /// As above, the inputs held in registers in runs, whole or not.
    #[test]
    fn holding_the_inputs_in_registers_keeps_the_softmax_sum(
        extents in (1_u64..=3, 1_u64..=9, 1_u64..=140, 1_u64..=140)
            .prop_map(|(rows, keys, depth, width)| Extents { rows, keys, depth, width }),
        warps in 1_u64..=5,
        tile in 1_u64..=3,
        run in 1_u64..=4,
    ) {
        let compute = attention(extents, false);

        check(
            held(&compute, [warps, tile, run]),
            &AttentionInputs::new(extents, None),
            extents,
        );
    }
}

/// The error validating `schedule` gives.
fn refusal(schedule: Schedule<Open>) -> ScheduleError {
    schedule.validate(&target()).unwrap_err()
}

#[test]
fn lanes_that_do_not_share_both_the_depth_and_the_elements_are_refused() {
    let compute = attention(EXTENTS, false);
    let bound = |axes: fn(&Nest) -> Vec<(LoopId, ThreadAxis)>| {
        let (mut schedule, nest) = open(&compute, 4);
        bind(&mut schedule, nest.warp, ThreadAxis::ThreadY).unwrap();
        for (loop_, axis) in axes(&nest) {
            bind(&mut schedule, loop_, axis).unwrap();
        }
        refusal(schedule)
    };

    let no_lanes = bound(|_| vec![]);
    let no_elements = bound(|nest| vec![(nest.depth_lane, ThreadAxis::ThreadX)]);
    let no_depth = bound(|nest| vec![(nest.element_lane, ThreadAxis::ThreadX)]);
    let a_third_axis = bound(|nest| {
        vec![
            (nest.depth_lane, ThreadAxis::ThreadX),
            (nest.element_lane, ThreadAxis::ThreadX),
            (nest.row, ThreadAxis::ThreadZ),
        ]
    });
    // Two steps each: loops of one extent, but not a warp's 32 lanes.
    let steps = bound(|nest| {
        vec![(nest.depth_step, ThreadAxis::ThreadX), (nest.element_step, ThreadAxis::ThreadX)]
    });

    for error in [no_lanes, no_elements, no_depth, a_third_axis, steps] {
        assert_eq!(error, SoftmaxSumError::Lanes.into());
    }
}

#[test]
fn lanes_over_the_rows_are_refused() {
    let extents = Extents { rows: 32, keys: 4, depth: 32, width: 2 };
    let (mut schedule, nest) = open(&attention(extents, false), 4);
    bind(&mut schedule, nest.warp, ThreadAxis::ThreadY).unwrap();
    bind(&mut schedule, nest.depth_lane, ThreadAxis::ThreadX).unwrap();
    bind(&mut schedule, nest.row, ThreadAxis::ThreadX).unwrap();

    assert_eq!(refusal(schedule), SoftmaxSumError::Lanes.into());
}

#[test]
fn partial_sums_past_shared_memory_are_refused() {
    let extents = Extents { rows: 1, keys: 32, depth: 32, width: 2048 };
    let (schedule, _) = shared(&attention(extents, false), 32);
    let limit = target().limits().block.smem;

    let bytes = 32 * (2 + 2048) * 4;
    assert_eq!(refusal(schedule), SoftmaxSumError::PartialsTooLarge { bytes, limit }.into());
}

#[test]
fn a_spatial_and_a_reduction_loop_on_one_axis_are_refused_outside_a_softmax_sum() {
    let compute = crate::schedule_support::reduction([32, 1, 32]);
    let mut schedule = Schedule::new(compute);
    let [row, _, reduced]: [LoopId; 3] = schedule.loops().nest().try_into().unwrap();
    bind(&mut schedule, row, ThreadAxis::ThreadX).unwrap();
    bind(&mut schedule, reduced, ThreadAxis::ThreadX).unwrap();

    assert_eq!(refusal(schedule), ScheduleError::AxisTaken(ThreadAxis::ThreadX));
}

#[test]
fn loops_of_two_extents_or_of_one_kind_cannot_share_an_axis() {
    let compute = attention(EXTENTS, false);
    let (mut schedule, nest) = open(&compute, 4);
    bind(&mut schedule, nest.depth_lane, ThreadAxis::ThreadX).unwrap();

    let longer = bind(&mut schedule, nest.element_step, ThreadAxis::ThreadX);
    let same_kind = bind(&mut schedule, nest.warp, ThreadAxis::ThreadX);
    bind(&mut schedule, nest.element_lane, ThreadAxis::ThreadX).unwrap();
    let third = bind(&mut schedule, nest.row, ThreadAxis::ThreadX);

    for refused in [longer, same_kind, third] {
        assert_eq!(refused, Err(ScheduleError::AxisTaken(ThreadAxis::ThreadX)));
    }
}
