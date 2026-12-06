//! Tuning records in compilation: a stage whose workload has one takes its
//! schedule, and a record that no longer applies is reported, its stage
//! taking its default.

use crate::{add, graph};
use ptxc_compiler::{Compilation, TuningRecords};
use ptxc_core::Microseconds;
use ptxc_graph::Graph;
use ptxc_loop::WorkloadKey;
use ptxc_loop::{ComputeDef, Primitive, Schedule, SplitFactor, ThreadAxis, print_trace};
use ptxc_program::Program;
use ptxc_schedule::{StaleReason, TuningRecord};
use ptxc_target::{SmVersion, preset};
use std::sync::Arc;

/// `x + y` over 5 elements, lowered for `sm_89`.
fn lowered() -> Compilation<ptxc_compiler::Lowered> {
    let sum: Graph = graph(|builder, x, y| vec![add(builder, x, y)]);
    let target = preset(SmVersion::SM_89).unwrap();
    Compilation::from_graph(sum, target).optimize().unwrap().partition().unwrap().lower().unwrap()
}

/// A record for the one stage `lowered` makes, of the trace `trace` gives
/// for its stage.
fn records_of(trace: impl FnOnce(&Arc<ComputeDef>) -> String) -> TuningRecords {
    let lowered = lowered();
    let stage = lowered.stages().next().unwrap();
    let mut records = TuningRecords::new();
    records.insert(TuningRecord {
        key: WorkloadKey::of(stage),
        target: SmVersion::SM_89,
        trace: trace(stage),
        latency: Microseconds::new(1.0),
    });
    records
}

/// Two blocks of 3 threads over the stage's one loop.
fn split_by_three(stage: &Arc<ComputeDef>) -> String {
    let mut schedule = Schedule::new(Arc::clone(stage));
    let nest = schedule.loops().nest().to_vec();
    let parts = schedule.split(nest[0], vec![SplitFactor::new(3).unwrap()]).unwrap();
    for (loop_, axis) in [(parts[0], ThreadAxis::BlockX), (parts[1], ThreadAxis::ThreadX)] {
        schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
    }
    print_trace(&schedule)
}

/// The threads of the one kernel `program` launches.
fn threads(program: &Program) -> [u32; 3] {
    let kernels: Vec<_> = program.kernels().iter().collect();
    let [kernel] = kernels.as_slice() else { panic!("{} kernels", kernels.len()) };
    kernel.launch.block.map(ptxc_target::ThreadsPerBlock::get)
}

#[test]
fn a_stage_with_a_record_takes_its_schedule() {
    // Blocks of 3 threads, where the default is one block of 5.
    let records = records_of(split_by_three);

    let tuned = lowered().schedule_with(&records).unwrap();
    let default = lowered().schedule().unwrap();

    assert_eq!(tuned.stale_records(), &[]);
    assert_eq!(threads(&tuned.emit().unwrap()), [3, 1, 1]);
    assert_eq!(threads(&default.emit().unwrap()), [5, 1, 1]);
}

#[test]
fn a_record_that_no_longer_replays_is_reported_and_its_stage_takes_its_default() {
    let records = records_of(|_| "unroll %nowhere\n".to_owned());

    let scheduled = lowered().schedule_with(&records).unwrap();

    let [stale] = scheduled.stale_records() else { panic!("{:?}", scheduled.stale_records()) };
    assert!(matches!(stale.reason, StaleReason::Replay(_)), "{stale}");
    assert_eq!(threads(&scheduled.emit().unwrap()), [5, 1, 1]);
}

#[test]
fn a_fused_stage_names_each_input_apart_so_a_trace_can_name_it() {
    // `(x + y) + x` fuses into one stage reading x twice and y once; each
    // add named its inputs `in0` and `in1`.
    let sum: Graph = graph(|builder, x, y| {
        let partial = add(builder, x, y);
        vec![add(builder, partial, x)]
    });
    let target = preset(SmVersion::SM_89).unwrap();
    let lowered = Compilation::from_graph(sum, target)
        .optimize()
        .unwrap()
        .partition()
        .unwrap()
        .lower()
        .unwrap();

    for stage in lowered.stages() {
        let mut names: Vec<&str> = stage.inputs().iter().map(|input| input.name.as_str()).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "{}", ptxc_loop::print_compute(stage));
        let trace =
            print_trace(&ptxc_schedule::default_schedule(Arc::clone(stage), &target).unwrap());
        assert!(
            ptxc_loop::parse_trace(Arc::clone(stage), &trace).unwrap().validate(&target).is_ok()
        );
    }
}
