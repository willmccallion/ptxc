//! Tuning records in compilation: a stage whose workload has one takes its
//! schedule, and a record that no longer applies is reported, its stage
//! taking its default.

use crate::{add, graph};
use ptxc_compiler::{Compilation, TuningRecords};
use ptxc_core::{Axis, DType, Dim, Microseconds, Shape};
use ptxc_graph::{
    F32Attr, Graph, GraphBuilder, LayerNormAttrs, LayerNormKind, Layout, NormOutputs, Op,
    StashType, TensorType, ValueName,
};
use ptxc_loop::WorkloadKey;
use ptxc_loop::{ComputeDef, Primitive, Schedule, SplitFactor, ThreadAxis, print_trace};
use ptxc_program::Program;
use ptxc_schedule::{StaleReason, TuningRecord, Workload};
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
    let Some(Workload::Stage(stage)) = lowered().workloads().into_iter().next() else {
        panic!("one stage")
    };
    let mut records = TuningRecords::new();
    records.insert(TuningRecord {
        key: WorkloadKey::of(&stage),
        target: SmVersion::SM_89,
        trace: trace(&stage),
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

    for workload in lowered.workloads() {
        let Workload::Stage(stage) = workload else { continue };
        let stage = &stage;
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

/// A layer norm of 4 rows of 64, lowered for `sm_89`: one chain.
fn layer_norm() -> Compilation<ptxc_compiler::Lowered> {
    let mut builder = GraphBuilder::new();
    let shape = Shape::new(vec![Dim::new(4), Dim::new(64)]).unwrap();
    let rows = builder.add_input(TensorType::new(DType::F32, shape, Layout::RowMajor));
    let scale = builder.add_input(crate::f32s(64));
    let attrs = LayerNormAttrs {
        kind: LayerNormKind::Layer(NormOutputs::Normalized),
        axis: Axis::new(1),
        epsilon: F32Attr::new(1e-5),
        stash: StashType::F32,
    };
    let outputs = builder.add_node(Op::LayerNorm(attrs), vec![rows, scale]).unwrap();
    for (value, name) in [(rows, "x"), (scale, "scale"), (outputs[0], "y")] {
        builder.set_name(value, ValueName::new(name.into()));
    }
    let target = preset(SmVersion::SM_89).unwrap();
    let graph = builder.finish(outputs).unwrap();
    Compilation::from_graph(graph, target).optimize().unwrap().partition().unwrap().lower().unwrap()
}

#[test]
fn a_chain_is_tuned_as_one_workload_and_takes_its_record() {
    let target = preset(SmVersion::SM_89).unwrap();
    let workloads = layer_norm().workloads();
    let chains: Vec<&Workload> =
        workloads.iter().filter(|workload| matches!(workload, Workload::Chain(_))).collect();
    let [chain] = chains[..] else { panic!("{workloads:?}") };
    let sketch = chain.sketches(&target).swap_remove(0);
    let trace = sketch.sketched(&ptxc_schedule::Point::new(vec![64, 1]), &target).unwrap().trace;
    let mut records = TuningRecords::new();
    records.insert(TuningRecord {
        key: chain.key(),
        target: SmVersion::SM_89,
        trace,
        latency: Microseconds::new(1.0),
    });

    let tuned = layer_norm().schedule_with(&records).unwrap();
    let default = layer_norm().schedule().unwrap();

    assert_eq!(tuned.stale_records(), &[]);
    let blocks = |program: &Program| -> Vec<u32> {
        program.kernels().iter().map(|kernel| kernel.launch.block[0].get()).collect()
    };
    assert!(blocks(&tuned.emit().unwrap()).contains(&64));
    assert!(blocks(&default.emit().unwrap()).contains(&32));
}
