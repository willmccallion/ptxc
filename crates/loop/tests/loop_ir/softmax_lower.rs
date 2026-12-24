//! Softmax sums lowered in one pass (D111): run on the loop interpreter
//! against a direct f64 softmax, on every nest validation accepts, and the
//! nests it refuses.

use crate::compute_build::{binary, load, shape};
use crate::interp::{floats, shaped, target};
use crate::lower::lower;
use crate::schedule_properties::Step;
use proptest::prelude::Strategy;
use ptxc_core::{DType, Dim, HostTensor, TensorData};
use ptxc_loop::{
    BinaryOp, ComputeBuilder, ComputeName, LoopId, Open, Primitive, ReduceOp, Scalar, Schedule,
    ScheduleError, SoftmaxSumError, SplitFactor, TensorExpr, TensorName, ThreadAxis, VarName, run,
};
use ptxc_testkit::golden;
use ptxc_testkit::softmax_sum::{
    Attention as Extents, AttentionInputs, Keys, SCALE, attention, keyed_attention,
};
use std::sync::Arc;

/// The softmax-weighted sums in f64, as the definition reads: the largest
/// logit subtracted before the exponentials, each divided by their sum.
pub(crate) fn expected(inputs: &AttentionInputs, extents: Extents) -> Vec<f64> {
    let Extents { rows, keys, depth, width } = extents;
    let [rows, keys, depth, width] =
        [rows, keys, depth, width].map(|extent| usize::try_from(extent).unwrap());
    let hidden = |row: usize, key: usize| {
        inputs.hidden.as_ref().is_some_and(|hidden| hidden[row * keys + key])
    };
    let logit = |row: usize, key: usize| {
        if hidden(row, key) {
            return f64::NEG_INFINITY;
        }
        let products = (0..depth).map(|at| {
            f64::from(inputs.q[row * depth + at]) * f64::from(inputs.k[key * depth + at])
        });
        SCALE * products.sum::<f64>()
    };
    let mut out = Vec::new();
    for row in 0..rows {
        let logits: Vec<f64> = (0..keys).map(|key| logit(row, key)).collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponentials: Vec<f64> = logits.iter().map(|logit| (logit - max).exp()).collect();
        let total: f64 = exponentials.iter().sum();
        for element in 0..width {
            let terms = (0..keys)
                .map(|key| exponentials[key] / total * f64::from(inputs.v[key * width + element]));
            out.push(terms.sum());
        }
    }
    out
}

/// Fails unless `actual` is `expected` within f32's rounding, NaN where it
/// is NaN.
pub(crate) fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (position, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let actual = f64::from(actual);
        let close = if expected.is_nan() {
            actual.is_nan()
        } else {
            (actual - expected).abs() <= 1e-5 * (1.0 + expected.abs())
        };
        assert!(close, "element {position}: {actual} against {expected}");
    }
}

/// The output `schedule` computes from `inputs`.
pub(crate) fn run_schedule(
    schedule: Schedule<Open>,
    inputs: &AttentionInputs,
    extents: Extents,
) -> Vec<f32> {
    floats(&run(&lower(schedule), &inputs.tensors(extents)).unwrap()[0])
}

/// The schedule's nest: `[row, e, key, d]` by default.
fn nest(schedule: &Schedule<Open>) -> Vec<LoopId> {
    schedule.loops().nest().to_vec()
}

fn split(schedule: &mut Schedule<Open>, loop_: LoopId, factor: u64) -> Vec<LoopId> {
    schedule.split(loop_, vec![SplitFactor::new(factor).unwrap()]).unwrap()
}

fn apply(schedule: &mut Schedule<Open>, primitive: Primitive) {
    schedule.apply(primitive).unwrap();
}

const EXTENTS: Extents = Extents { rows: 3, keys: 7, depth: 5, width: 4 };

#[test]
fn the_default_nest_computes_each_element_in_one_pass() {
    let compute = attention(EXTENTS, false);
    let inputs = AttentionInputs::new(EXTENTS, None);

    let actual = run_schedule(Schedule::new(compute), &inputs, EXTENTS);

    assert_close(&actual, &expected(&inputs, EXTENTS));
}

#[test]
fn a_thread_per_row_shares_each_keys_logit_across_the_elements() {
    let compute = attention(EXTENTS, false);
    let inputs = AttentionInputs::new(EXTENTS, None);
    let mut schedule = Schedule::new(compute);
    let [row, element, key, depth] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::Reorder { order: vec![key, depth, element] });
    apply(&mut schedule, Primitive::Bind { loop_: row, axis: ThreadAxis::ThreadX });

    let actual = run_schedule(schedule, &inputs, EXTENTS);

    assert_close(&actual, &expected(&inputs, EXTENTS));
}

#[test]
fn rows_inside_the_keys_keep_a_maximum_and_sum_each() {
    let compute = attention(EXTENTS, false);
    let inputs = AttentionInputs::new(EXTENTS, None);
    let mut schedule = Schedule::new(compute);
    let [row, _, key, _] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::Reorder { order: vec![key, row] });

    let actual = run_schedule(schedule, &inputs, EXTENTS);

    assert_close(&actual, &expected(&inputs, EXTENTS));
}

#[test]
fn uneven_splits_of_rows_keys_and_depth_skip_their_overhang() {
    let compute = attention(EXTENTS, false);
    let inputs = AttentionInputs::new(EXTENTS, None);
    let mut schedule = Schedule::new(compute);
    let [row, element, key, depth] = nest(&schedule)[..] else { panic!() };
    let rows = split(&mut schedule, row, 2);
    let keys = split(&mut schedule, key, 3);
    let depths = split(&mut schedule, depth, 2);
    let order = vec![keys[0], keys[1], depths[0], element, depths[1]];
    apply(&mut schedule, Primitive::Reorder { order });
    apply(&mut schedule, Primitive::Bind { loop_: rows[0], axis: ThreadAxis::BlockX });
    apply(&mut schedule, Primitive::Bind { loop_: rows[1], axis: ThreadAxis::ThreadX });

    let actual = run_schedule(schedule, &inputs, EXTENTS);

    assert_close(&actual, &expected(&inputs, EXTENTS));
}

#[test]
fn hidden_keys_weigh_nothing_and_a_row_hiding_every_key_is_nan() {
    let extents = Extents { rows: 3, keys: 4, depth: 2, width: 2 };
    let compute = attention(extents, true);
    let hidden = vec![
        true, false, true, false, // the first key hidden before any is visible
        false, false, false, true, // the last hidden
        true, true, true, true, // every key hidden
    ];
    let inputs = AttentionInputs::new(extents, Some(hidden));

    let actual = run_schedule(Schedule::new(compute), &inputs, extents);

    let expected = expected(&inputs, extents);
    assert!(expected[..4].iter().all(|value| value.is_finite()));
    assert!(expected[4..].iter().all(|value| value.is_nan()));
    assert_close(&actual, &expected);
}

#[test]
fn a_softmax_sum_over_no_keys_is_zero() {
    let extents = Extents { rows: 2, keys: 0, depth: 3, width: 2 };
    let compute = attention(extents, false);
    let inputs = AttentionInputs::new(extents, None);

    let actual = run_schedule(Schedule::new(compute), &inputs, extents);

    assert_eq!(actual, [0.0; 4]);
}

#[test]
fn a_product_over_an_axis_no_index_reads_runs_its_every_iteration() {
    let mut compute = ComputeBuilder::new(ComputeName::new("counted"));
    let value = compute.input(TensorName::new("v"), DType::F32, shape(&[3]));
    let (_, _) = compute.spatial(VarName::new("one"), Dim::new(1));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(3));
    let (count_axis, _) = compute.reduce_axis(VarName::new("count"), Dim::new(4));
    let count = TensorExpr::Reduce {
        op: ReduceOp::Sum,
        axes: vec![count_axis],
        body: Box::new(TensorExpr::Const(Scalar::float(DType::F32, 1.0).unwrap())),
    };
    let logit = binary(BinaryOp::Mul, count, load(value, &[key]));
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(logit),
        value: Box::new(load(value, &[key])),
        visible: None,
    };
    compute.output(TensorName::new("y"), weighted);
    let schedule = Schedule::new(Arc::new(compute.finish().unwrap()));
    let inputs = [HostTensor::vector(TensorData::F32(vec![0.0, 0.25, 0.5]))];

    let actual = floats(&run(&lower(schedule), &inputs).unwrap()[0]);

    let weights = [0.0_f64, 1.0, 2.0].map(f64::exp);
    let weighted = 0.5_f64.mul_add(weights[2], 0.25 * weights[1]);
    let expected = weighted / weights.iter().sum::<f64>();
    assert_close(&actual, &[expected]);
}

/// The error validating `schedule` gives.
fn refusal(schedule: Schedule<Open>) -> ScheduleError {
    schedule.validate(&target()).unwrap_err()
}

fn named(name: &str) -> VarName {
    VarName::new(name)
}

#[test]
fn a_key_loop_inside_the_products_loop_is_refused() {
    let mut schedule = Schedule::new(attention(EXTENTS, false));
    let [_, _, key, depth] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::Reorder { order: vec![depth, key] });

    assert_eq!(refusal(schedule), SoftmaxSumError::KeyInside(named("key")).into());
}

#[test]
fn a_key_loop_inside_a_spatial_loop_inside_the_keys_is_refused() {
    let mut schedule = Schedule::new(attention(EXTENTS, false));
    let [_, element, key, _] = nest(&schedule)[..] else { panic!() };
    let keys = split(&mut schedule, key, 3);
    apply(&mut schedule, Primitive::Reorder { order: vec![keys[0], element] });

    assert_eq!(refusal(schedule), SoftmaxSumError::KeyInside(named("key.1")).into());
}

#[test]
fn a_loop_over_keys_and_depth_at_once_is_refused() {
    let mut schedule = Schedule::new(attention(EXTENTS, false));
    let [_, _, key, depth] = nest(&schedule)[..] else { panic!() };
    let fused = schedule.fuse(vec![key, depth]).unwrap();
    let name = schedule.loops().loops()[fused].name.clone();

    assert_eq!(refusal(schedule), SoftmaxSumError::KeysWithProduct(name).into());
}

#[test]
fn a_key_loop_bound_to_threads_is_refused() {
    let mut schedule = Schedule::new(attention(EXTENTS, false));
    let [_, _, key, _] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::Bind { loop_: key, axis: ThreadAxis::ThreadX });

    assert_eq!(refusal(schedule), SoftmaxSumError::Bound(named("key")).into());
}

#[test]
fn a_vectorized_loop_is_refused() {
    let mut schedule = Schedule::new(attention(EXTENTS, false));
    let [_, element, key, depth] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::Reorder { order: vec![key, depth, element] });
    apply(&mut schedule, Primitive::Vectorize { loop_: element });

    assert_eq!(refusal(schedule), SoftmaxSumError::Vectorized(named("e")).into());
}

#[test]
fn a_staged_input_is_refused() {
    let compute = attention(EXTENTS, false);
    let values = compute.inputs().iter_enumerated().nth(2).unwrap().0;
    let mut schedule = Schedule::new(compute);
    let [row, ..] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::CacheRead { tensor: values, at: row });

    assert_eq!(refusal(schedule), SoftmaxSumError::Staged.into());
}

#[test]
fn a_gathered_index_is_refused() {
    let mut compute = ComputeBuilder::new(ComputeName::new("gathered"));
    let value = compute.input(TensorName::new("v"), DType::F32, shape(&[4]));
    let order = compute.input(TensorName::new("order"), DType::I64, shape(&[4]));
    let (_, _) = compute.spatial(VarName::new("one"), Dim::new(1));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(4));
    let picked = compute.loaded_index(VarName::new("picked"), order, vec![key]);
    let four = compute.exprs().constant(4);
    let wrapped = compute.exprs().floor_mod(picked, four);
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(load(value, &[wrapped])),
        value: Box::new(load(value, &[key])),
        visible: None,
    };
    compute.output(TensorName::new("y"), weighted);
    let schedule = Schedule::new(Arc::new(compute.finish().unwrap()));

    assert_eq!(refusal(schedule), SoftmaxSumError::Gather.into());
}

proptest::proptest! {
    #![proptest_config(crate::cases(128))]

    /// Any nest validation accepts computes the f64 softmax within f32's
    /// rounding.
    #[test]
    fn every_accepted_nest_computes_the_softmax_sum(
        extents in (1_u64..=4, 0_u64..=6, 1_u64..=4, 1_u64..=4)
            .prop_map(|(rows, keys, depth, width)| Extents { rows, keys, depth, width }),
        steps in proptest::collection::vec(crate::schedule_properties::step(), 0..6),
        binds in proptest::collection::vec((0_usize..6, 0_usize..4), 0..3),
    ) {
        let compute = attention(extents, false);
        let inputs = AttentionInputs::new(extents, None);
        let schedule = shaped(&compute, &steps, &binds);
        if let Ok(validated) = schedule.validate(&target()) {
            let actual = run(&validated.lower(), &inputs.tensors(extents)).unwrap();
            assert_close(&floats(&actual[0]), &expected(&inputs, extents));
        }
    }
}

/// Each row's keys after its own hidden, as a mask the reference reads.
pub(crate) fn causal_hiding(extents: Extents) -> Vec<bool> {
    (0..extents.rows).flat_map(|row| (0..extents.keys).map(move |key| key > row)).collect()
}

#[test]
fn a_limited_softmax_sum_sees_each_rows_keys_up_to_its_own_on_any_nest() {
    let extents = Extents { rows: 5, keys: 5, depth: 3, width: 4 };
    let compute = keyed_attention(extents, (false, Keys::UpToRow { past: 0 }), DType::F32);
    let inputs = AttentionInputs::new(extents, None);
    let reference = AttentionInputs { hidden: Some(causal_hiding(extents)), ..inputs.clone() };
    let expected = expected(&reference, extents);
    let default = Schedule::new(Arc::clone(&compute));
    let mut rows_inside = Schedule::new(Arc::clone(&compute));
    let [row, _, key, _] = nest(&rows_inside)[..] else { panic!() };
    apply(&mut rows_inside, Primitive::Reorder { order: vec![key, row] });

    for schedule in [default, rows_inside] {
        let actual = run_schedule(schedule, &inputs, extents);

        assert_close(&actual, &expected);
    }
}

#[test]
fn a_limit_reading_the_keys_is_refused() {
    let mut compute = ComputeBuilder::new(ComputeName::new("limited"));
    let value = compute.input(TensorName::new("v"), DType::F32, shape(&[3]));
    let (_, _) = compute.spatial(VarName::new("one"), Dim::new(1));
    let (key_axis, key) = compute.reduce_axis(VarName::new("key"), Dim::new(3));
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(load(value, &[key])),
        value: Box::new(load(value, &[key])),
        visible: Some(key),
    };
    compute.output(TensorName::new("y"), weighted);

    let error = compute.finish().unwrap_err();

    assert_eq!(error, ptxc_loop::ComputeError::ReduceAxisOutOfScope(VarName::new("key")));
}

#[test]
fn keys_fused_with_the_depth_and_split_unevenly_skip_their_overhang() {
    let extents = Extents { rows: 1, keys: 2, depth: 2, width: 1 };
    let compute = attention(extents, false);
    let inputs = AttentionInputs::new(extents, None);
    let steps =
        [Step::Fuse { position: 2, count: 2 }, Step::Split { position: 2, factors: vec![3, 2] }];
    let validated = shaped(&compute, &steps, &[]).validate(&target()).unwrap();

    let actual = run(&validated.lower(), &inputs.tensors(extents)).unwrap();

    assert_close(&floats(&actual[0]), &expected(&inputs, extents));
}

/// Elements inside the keys split unevenly guard the elements alone: the
/// row's update, outside them, needs no check that a key exists.
#[test]
fn elements_split_unevenly_inside_the_keys_guard_the_elements_and_not_the_rows() {
    let extents = Extents { rows: 2, keys: 3, depth: 2, width: 3 };
    let compute = attention(extents, false);
    let inputs = AttentionInputs::new(extents, None);
    let mut schedule = Schedule::new(compute);
    let [_, element, key, depth] = nest(&schedule)[..] else { panic!() };
    apply(&mut schedule, Primitive::Reorder { order: vec![key, depth, element] });
    let factor = ptxc_loop::SplitFactor::new(2).unwrap();
    apply(&mut schedule, Primitive::Split { loop_: element, factors: vec![factor] });
    let kernel = schedule.validate(&target()).unwrap().lower();

    let actual = run(&kernel, &inputs.tensors(extents)).unwrap();

    assert_close(&floats(&actual[0]), &expected(&inputs, extents));
    golden::check("lower/softmax_uneven_elements.txt", &ptxc_loop::print_kernel(&kernel)).unwrap();
}
