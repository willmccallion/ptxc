//! Tuning records: a workload's key, the fastest record kept for each
//! workload and target, and the schedule a record replays to.

use crate::matmul::{PLAIN, product};
use crate::shape;
use ptxc_core::{DType, Dim, Microseconds};
use ptxc_loop::{
    ComputeBuilder, ComputeDef, ComputeName, ScheduleError, TensorExpr, TensorName, VarName,
    print_trace,
};
use ptxc_schedule::{
    RecordError, StaleReason, TuningRecord, TuningRecords, WorkloadKey, default_schedule,
};
use ptxc_target::{SmVersion, preset};
use std::sync::Arc;

const SM_89: SmVersion = SmVersion::new(8, 9);

/// `y[i] = x[i]` over `length` elements, named `name`.
fn copy(name: &str, length: u64) -> ComputeDef {
    let mut compute = ComputeBuilder::new(ComputeName::new(name));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[length]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(length));
    compute.output(TensorName::new("y"), TensorExpr::load(x, vec![i]));
    compute.finish().unwrap()
}

#[test]
fn a_workload_s_key_ignores_its_name_and_tells_shapes_apart() {
    let key = WorkloadKey::of(&copy("copy_3", 64));

    assert_eq!(key, WorkloadKey::of(&copy("copy_7", 64)));
    assert_ne!(key, WorkloadKey::of(&copy("copy_3", 65)));
    assert_eq!(key.to_string().len(), 16);
}

fn record(key: WorkloadKey, trace: &str, latency: f64) -> TuningRecord {
    TuningRecord {
        key,
        target: SM_89,
        trace: trace.to_owned(),
        latency: Microseconds::new(latency),
    }
}

#[test]
fn the_fastest_record_of_a_workload_on_a_target_is_kept() {
    let key = WorkloadKey::of(&product(DType::F32, [1, 64, 64, 32], PLAIN));
    let lines = [record(key, "slow", 9.0), record(key, "fast", 4.0), record(key, "slower", 12.0)]
        .map(|record| record.to_line())
        .join("\n");

    let records = TuningRecords::parse(&format!("{lines}\n\n")).unwrap();

    assert_eq!(records.best(key, SM_89).map(|kept| kept.trace.as_str()), Some("fast"));
    assert_eq!(records.best(key, SmVersion::new(8, 0)), None);
}

#[test]
fn of_records_equally_fast_the_first_is_kept() {
    let key = WorkloadKey::of(&product(DType::F32, [1, 64, 64, 32], PLAIN));
    let lines = [record(key, "first", 4.0), record(key, "second", 4.0)].map(|r| r.to_line());

    let records = TuningRecords::parse(&lines.join("\n")).unwrap();

    assert_eq!(records.best(key, SM_89).map(|kept| kept.trace.as_str()), Some("first"));
}

#[test]
fn a_record_reads_back_from_its_line() {
    let key = WorkloadKey::of(&product(DType::F32, [1, 64, 64, 32], PLAIN));
    let written = record(key, "split %i [4]\nunroll %i.1\n", 3.5);

    let records = TuningRecords::parse(&written.to_line()).unwrap();

    assert_eq!(records.best(key, SM_89), Some(&written));
}

#[test]
fn a_line_that_is_not_a_record_names_itself() {
    let key = WorkloadKey::of(&product(DType::F32, [1, 64, 64, 32], PLAIN));
    let good = record(key, "", 1.0).to_line();
    let line = |text: &str| TuningRecords::parse(&format!("{good}\n{text}")).err().map(|e| e.line);

    assert_eq!(line("not json"), Some(2));
    assert_eq!(line(r#"{"key":"zz","target":"sm_89","trace":"","latency_us":1}"#), Some(2));
    assert_eq!(line(r#"{"key":"00","target":"gfx90a","trace":"","latency_us":1}"#), Some(2));
    assert_eq!(line(r#"{"key":"00","target":"sm_89","trace":"","latency_us":-1}"#), Some(2));
    assert_eq!(line(r#"{"key":"00","target":"sm_89","trace":"","latency_us":0}"#), None);
    let error = TuningRecords::parse("{}").unwrap_err();
    assert!(matches!(error, RecordError { line: 1, .. }), "{error}");
}

#[test]
fn a_workload_with_a_record_replays_its_trace_and_one_without_has_none() {
    let target = preset(SM_89).unwrap();
    let compute = product(DType::F32, [1, 3, 300, 64], PLAIN);
    let other = product(DType::F32, [1, 64, 64, 32], PLAIN);
    let trace = print_trace(&default_schedule(Arc::clone(&compute), &target).unwrap());
    let mut records = TuningRecords::new();
    records.insert(record(WorkloadKey::of(&compute), &trace, 2.0));
    records.insert(record(WorkloadKey::of(&other), "unroll %nowhere", 2.0));

    let replayed = records.schedule(&compute, &target).unwrap().unwrap();
    let stale = records.schedule(&other, &target).unwrap();
    let missing = records.schedule(&product(DType::F32, [1, 8, 8, 8], PLAIN), &target);

    assert_eq!(print_trace(&replayed), trace);
    let line = |reason| match reason {
        StaleReason::Replay(error) => Some(error.line),
        StaleReason::Invalid(_) => None,
    };
    assert_eq!(stale.err().and_then(|stale| line(stale.reason)), Some(1));
    assert!(missing.is_none());
}

#[test]
fn a_record_whose_schedule_the_target_cannot_run_is_stale() {
    // Bound to 2048 threads a block, past the target's 1024.
    let target = preset(SM_89).unwrap();
    let compute = Arc::new(copy("copy", 4096));
    let mut records = TuningRecords::new();
    let trace = "split %i [2048]\nbind %i.1 threadIdx.x\n";
    records.insert(record(WorkloadKey::of(&compute), trace, 1.0));

    let stale = records.schedule(&compute, &target).unwrap().err().unwrap();

    assert!(matches!(stale.reason, StaleReason::Invalid(ScheduleError::AxisTooLarge { .. })));
}
