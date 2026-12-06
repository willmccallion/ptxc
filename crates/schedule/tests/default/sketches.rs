//! Sketches: every workload's default schedule is a point of its default
//! sketch, and every point of every sketch either gives a schedule that
//! computes what the serial schedule does, or is rejected with a reason.

use crate::matmul::{Layout, PLAIN, inputs, product};
use crate::{argmax, stage, sum};
use proptest::prelude::*;
use ptxc_core::{DType, HostTensor};
use ptxc_loop::{ComputeDef, Schedule, print_trace, run};
use ptxc_schedule::{Point, RuleError, default_schedule, default_sketch, sketches};
use ptxc_target::{SmVersion, Target, preset};
use std::sync::Arc;

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

/// Workloads of every rule.
fn workloads() -> Vec<Arc<ComputeDef>> {
    vec![
        stage(&[4, 300], 0, None),
        stage(&[3, 300], 1, Some(sum)),
        stage(&[64, 8], 1, Some(argmax)),
        product(DType::F32, [2, 70, 45, 20], Layout { b_transposed: true, ..PLAIN }),
        product(DType::F32, [1, 3, 300, 64], PLAIN),
        product(DType::F16, [1, 256, 256, 64], PLAIN),
    ]
}

#[test]
fn every_default_schedule_is_its_default_sketch_at_its_default_point() {
    let target = target();
    for compute in workloads() {
        let sketch = default_sketch(&compute, &target);
        let point = sketch.default_point(&target);

        let schedule = sketch.schedule(&point, &target).unwrap();

        assert!(sketch.space().contains(&point), "{} {point}", sketch.rule());
        let default = default_schedule(Arc::clone(&compute), &target).unwrap();
        assert_eq!(print_trace(&schedule), print_trace(&default));
    }
}

#[test]
fn each_workload_has_a_sketch_of_every_rule_that_schedules_it() {
    let target = target();
    let rules = |compute: &Arc<ComputeDef>| -> Vec<&str> {
        sketches(compute, &target).iter().map(ptxc_schedule::Sketch::rule).collect()
    };
    let [elementwise, summed, _, simt, _, f16] = workloads().try_into().unwrap();

    assert_eq!(rules(&elementwise), ["elementwise"]);
    assert_eq!(rules(&summed), ["thread_per_output", "block_per_row"]);
    assert_eq!(rules(&simt), ["cuda_cores"]);
    assert_eq!(rules(&f16), ["tensor_cores", "cuda_cores"]);
}

#[test]
fn a_point_outside_a_sketch_s_space_is_rejected() {
    let target = target();
    let compute = product(DType::F32, [1, 64, 64, 32], PLAIN);
    let sketch = default_sketch(&compute, &target);
    let outside = [Point::new(vec![3, 16, 4, 4, 32, 3]), Point::new(vec![16, 16])];

    for point in outside {
        let rejected = sketch.schedule(&point, &target);

        let Err(error @ RuleError::OutsideSpace { .. }) = rejected else { panic!("{point}") };
        assert!(error.to_string().contains(&point.to_string()), "{error}");
    }
}

/// The bits of the outputs `schedule`'s kernel computes from `inputs`.
fn bits(schedule: &Schedule<ptxc_loop::Validated>, inputs: &[HostTensor]) -> Vec<Vec<u8>> {
    let outputs = run(&schedule.lower(), inputs).unwrap();
    outputs.iter().map(|output| output.data().to_le_bytes()).collect()
}

/// A point of a space with `sizes` values per knob, from `picks`.
fn point_of(space: &ptxc_schedule::SearchSpace, picks: &[usize]) -> Point {
    let values =
        space.knobs().iter().zip(picks).map(|(knob, &pick)| knob.values[pick % knob.values.len()]);
    Point::new(values.collect())
}

proptest! {
    #![proptest_config(crate::cases(48))]

    /// Every point of every sketch of a small product gives a schedule
    /// summing each output in the serial order, so exactly what the serial
    /// schedule computes, or is rejected by validation.
    #[test]
    fn every_point_of_a_product_s_sketches_computes_the_serial_result_or_is_rejected(
        extents in [1_u64..=2, 1_u64..=40, 1_u64..=40, 1_u64..=40],
        b_transposed in any::<bool>(),
        picks in prop::collection::vec(0_usize..8, 6),
    ) {
        let target = target();
        let compute = product(DType::F32, extents, Layout { b_transposed, ..PLAIN });
        let values: Vec<f32> = (0..1000_u16).map(|n| (f32::from(n) * 0.37).sin()).collect();
        let inputs = inputs(&compute, &values);
        let serial = Schedule::new(Arc::clone(&compute)).validate(&target).unwrap();
        let expected = bits(&serial, &inputs);
        for sketch in sketches(&compute, &target) {
            let point = point_of(&sketch.space(), &picks);
            match sketch.schedule(&point, &target) {
                Ok(schedule) => prop_assert_eq!(bits(&schedule, &inputs), expected.clone()),
                Err(RuleError::Schedule(_)) => {}
                Err(other) => prop_assert!(false, "{} {point}: {other}", sketch.rule()),
            }
        }
    }
}
