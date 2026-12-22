//! The tuner without a GPU: the roofline model stands in for measurements,
//! so a run's spending, records and bests can be checked.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use ptxc_autotune::{ModelOnly, RoundReport, Task, Tuner, Tuning, ranking, tasks};
use ptxc_core::{DType, Dim, Idx, Layout, Microseconds, Shape};
use ptxc_cost_model::{Boosting, DeviceRates, LearnedModel, Roofline};
use ptxc_loop::{
    BinaryOp, ChainInput, ChainParamId, ChainStageId, ComputeBuilder, ComputeChain, ComputeDef,
    ComputeName, ReduceOp, TensorExpr, TensorName, TensorParam, VarName, WorkloadKey, print_trace,
};
use ptxc_schedule::{TuningRecord, TuningRecords, Workload, default_schedule};
use ptxc_target::{SmVersion, Target, preset};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::Arc;

/// An RTX 4060 Ti's rates, roughly.
const RATES: DeviceRates = DeviceRates {
    sms: 34,
    cuda_flops_per_us: 2.2e7,
    tensor_flops_per_us: 8.8e7,
    global_bytes_per_us: 2.88e5,
    shared_bytes_per_us: 4.4e6,
    launch: Microseconds::new(3.0),
};

fn target() -> Target {
    preset(SmVersion::SM_89).unwrap()
}

fn shape(dims: &[u64]) -> Shape {
    Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
}

/// `out[i, j] = sum over k of a[i, k] * b[k, j]` in f32.
fn product([rows, columns, depth]: [u64; 3]) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("product"));
    let lhs = compute.input(TensorName::new("a"), DType::F32, shape(&[rows, depth]));
    let rhs = compute.input(TensorName::new("b"), DType::F32, shape(&[depth, columns]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(rows));
    let (_, j) = compute.spatial(VarName::new("j"), Dim::new(columns));
    let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(depth));
    let body = TensorExpr::Binary(
        BinaryOp::Mul,
        Box::new(TensorExpr::load(lhs, vec![i, k])),
        Box::new(TensorExpr::load(rhs, vec![k, j])),
    );
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body: Box::new(body) };
    compute.output(TensorName::new("out"), sum);
    Arc::new(compute.finish().unwrap())
}

/// `y[i] = x[i] + x[i]` over `length` f32 elements.
fn double(length: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("double"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[length]));
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(length));
    let load = || Box::new(TensorExpr::load(x, vec![i]));
    compute.output(TensorName::new("y"), TensorExpr::Binary(BinaryOp::Add, load(), load()));
    Arc::new(compute.finish().unwrap())
}

/// Each of `stages` as a workload of its own.
fn workloads(stages: &[Arc<ComputeDef>]) -> Vec<Workload> {
    stages.iter().map(|stage| Workload::Stage(Arc::clone(stage))).collect()
}

/// A tuner of `stages` on the roofline's predictions.
fn tuner(stages: &[Arc<ComputeDef>], tuning: Tuning) -> Tuner<ModelOnly<Roofline>> {
    let measurer = ModelOnly::new(Roofline::new(RATES, *target().limits()));
    let model = LearnedModel::new(*target().limits(), Boosting::DEFAULT);
    Tuner::new(tasks(workloads(stages)), (target(), measurer), model, tuning)
}

/// Every round's report of a run of `stages`.
fn reports(stages: &[Arc<ComputeDef>], tuning: Tuning) -> Vec<RoundReport> {
    let mut reports = Vec::new();
    tuner(stages, tuning)
        .tune(|report| {
            reports.push(report);
            Ok::<(), Infallible>(())
        })
        .unwrap();
    reports
}

#[test]
fn tasks_are_distinct_workloads_weighted_by_their_stages() {
    let stages = [product([64, 64, 64]), double(256), product([64, 64, 64])];

    let found: Vec<(WorkloadKey, u32)> =
        tasks(workloads(&stages)).iter().map(|task: &Task| (task.key, task.occurrences)).collect();

    assert_eq!(found, [(WorkloadKey::of(&stages[0]), 2), (WorkloadKey::of(&stages[1]), 1)]);
}

#[test]
fn a_run_spends_its_trials_in_rounds_trying_every_task_first() {
    let stages = [product([256, 256, 256]), product([64, 512, 128])];
    let tuning = Tuning { trials: 40, round: 8, seed: 1 };

    let reports = reports(&stages, tuning);

    let measured: usize =
        reports.iter().map(|report| report.records.len() + report.failures.len()).sum();
    assert_eq!(measured, 40);
    let first: Vec<WorkloadKey> = reports.iter().take(2).map(|report| report.task).collect();
    assert_eq!(first, [WorkloadKey::of(&stages[0]), WorkloadKey::of(&stages[1])]);
}

#[test]
fn a_task_s_first_round_measures_its_default_schedule_first() {
    let stage = product([256, 256, 256]);
    let tuning = Tuning { trials: 8, round: 8, seed: 2 };

    let reports = reports(std::slice::from_ref(&stage), tuning);

    let default = print_trace(&default_schedule(Arc::clone(&stage), &target()).unwrap());
    assert_eq!(reports[0].records[0].trace, default);
}

#[test]
fn every_record_replays_and_a_task_s_best_never_rises() {
    let stages = [product([512, 512, 512]), double(1 << 16)];
    let tuning = Tuning { trials: 64, round: 8, seed: 3 };

    let reports = reports(&stages, tuning);

    let mut bests: HashMap<WorkloadKey, Microseconds> = HashMap::new();
    for report in &reports {
        let best = report.best.unwrap();
        if let Some(before) = bests.insert(report.task, best) {
            assert!(best <= before, "{best:?} after {before:?}");
        }
    }
    let mut records = TuningRecords::new();
    for record in reports.iter().flat_map(|report| report.records.clone()) {
        records.insert(record);
    }
    for stage in &stages {
        let workload = Workload::Stage(Arc::clone(stage));
        assert!(matches!(records.kernel(&workload, &target()), Some(Ok(_))));
    }
}

#[test]
fn a_run_ends_once_every_task_s_space_is_measured_out() {
    // An elementwise task's space is a handful of block sizes.
    let tuning = Tuning { trials: 100_000, round: 8, seed: 4 };

    let reports = reports(&[double(4096)], tuning);

    let measured: usize =
        reports.iter().map(|report| report.records.len() + report.failures.len()).sum();
    assert!(measured < 100, "{measured}");
}

#[test]
fn a_resumed_run_starts_from_the_earlier_best_and_measures_no_trace_again() {
    let stages = [product([256, 256, 256])];
    let earlier: Vec<TuningRecord> = reports(&stages, Tuning { trials: 24, round: 8, seed: 5 })
        .into_iter()
        .flat_map(|report| report.records)
        .collect();
    let earlier_best =
        earlier.iter().map(|record| record.latency).min_by(|a, b| a.get().total_cmp(&b.get()));
    let mut resumed = tuner(&stages, Tuning { trials: 16, round: 8, seed: 6 });

    let stale = resumed.resume(&earlier);
    let mut later = Vec::new();
    resumed
        .tune(|report| {
            later.push(report);
            Ok::<(), Infallible>(())
        })
        .unwrap();

    assert!(stale.is_empty(), "{stale:?}");
    assert!(later.iter().all(|report| report.best <= earlier_best));
    let traces: HashSet<&str> = earlier.iter().map(|record| record.trace.as_str()).collect();
    for record in later.iter().flat_map(|report| &report.records) {
        assert!(!traces.contains(record.trace.as_str()), "{}", record.trace);
    }
}

#[test]
fn a_record_whose_trace_no_longer_replays_is_returned_stale() {
    let stage = product([64, 64, 64]);
    let record = TuningRecord {
        key: WorkloadKey::of(&stage),
        target: SmVersion::SM_89,
        trace: "split %nowhere 4".to_owned(),
        latency: Microseconds::new(1.0),
    };
    let mut tuner = tuner(std::slice::from_ref(&stage), Tuning { trials: 8, round: 8, seed: 7 });

    let stale = tuner.resume(&[record]);

    assert_eq!(stale.len(), 1);
}

#[test]
fn the_roofline_ranks_its_own_measurements_perfectly_and_the_learned_model_well() {
    // The roofline stands in for the GPU, so it ranks every pair rightly.
    let stages: Vec<Arc<ComputeDef>> = [128, 256, 512, 768, 1024, 2048]
        .into_iter()
        .map(|size| product([size, size, 256]))
        .collect();
    let records: Vec<TuningRecord> = reports(&stages, Tuning { trials: 192, round: 8, seed: 8 })
        .into_iter()
        .flat_map(|report| report.records)
        .collect();

    let (ranking, stale) = ranking(
        &tasks(workloads(&stages)),
        &records,
        (target(), RATES),
        NonZeroUsize::new(3).unwrap(),
    );

    assert!(stale.is_empty(), "{stale:?}");
    assert_eq!(ranking.trained + ranking.held_out, records.len());
    assert_eq!(ranking.roofline, Some(1.0));
    assert!(ranking.learned.unwrap() > 0.5, "{ranking:?}");
}

#[test]
fn a_point_that_fails_is_spent_and_reported_with_why() {
    let tuning = Tuning { trials: 80, round: 8, seed: 1 };

    let reports = reports(&[product([512, 512, 512])], tuning);

    let failed: usize = reports.iter().map(|report| report.failures.len()).sum();
    let timed: usize = reports.iter().map(|report| report.records.len()).sum();
    assert!(failed > 0);
    assert_eq!(timed + failed, 80);
}

#[test]
fn a_first_round_measures_the_default_and_a_round_of_random_points() {
    let reports = reports(&[product([512, 512, 512])], Tuning { trials: 8, round: 8, seed: 2 });

    assert_eq!(reports[0].records.len() + reports[0].failures.len(), 8);
}

#[test]
fn once_trained_the_model_steers_rounds_to_faster_kernels_than_random_ones() {
    // The first round's points but the default are random; later rounds'
    // are mostly the model's best, so their median latency is far lower.
    let reports = reports(&[product([512, 512, 512])], Tuning { trials: 96, round: 8, seed: 3 });

    let median = |mut latencies: Vec<f64>| {
        latencies.sort_by(f64::total_cmp);
        latencies[latencies.len() / 2]
    };
    let latencies = |reports: &[RoundReport]| -> Vec<f64> {
        reports
            .iter()
            .flat_map(|report| &report.records)
            .map(|record| record.latency.get())
            .collect()
    };
    let random = median(latencies(&reports[..1])[1..].to_vec());
    let steered = median(latencies(&reports[2..]));
    assert!(steered < random / 2.0, "steered {steered}, random {random}");
}

/// `mean[r] = sum over c of x[r, c]` and then `x[r, c] - mean[r]`, over 8
/// rows of 256, as one chain.
fn centring() -> Arc<ComputeChain> {
    let shape = |dims: &[u64]| Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
    let mut mean = ComputeBuilder::new(ComputeName::new("mean"));
    let x = mean.input(TensorName::new("x"), DType::F32, shape(&[8, 256]));
    let (_, row) = mean.spatial(VarName::new("r"), Dim::new(8));
    let (axis, column) = mean.reduce_axis(VarName::new("c"), Dim::new(256));
    let body = Box::new(TensorExpr::load(x, vec![row, column]));
    mean.output(
        TensorName::new("mean"),
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body },
    );
    let mut centred = ComputeBuilder::new(ComputeName::new("centred"));
    let x = centred.input(TensorName::new("x"), DType::F32, shape(&[8, 256]));
    let means = centred.input(TensorName::new("mean"), DType::F32, shape(&[8]));
    let (_, row) = centred.spatial(VarName::new("r"), Dim::new(8));
    let (_, column) = centred.spatial(VarName::new("c"), Dim::new(256));
    let difference = TensorExpr::Binary(
        BinaryOp::Sub,
        Box::new(TensorExpr::load(x, vec![row, column])),
        Box::new(TensorExpr::load(means, vec![row])),
    );
    centred.output(TensorName::new("y"), difference);
    let param = TensorParam {
        name: TensorName::new("x"),
        dtype: DType::F32,
        shape: shape(&[8, 256]),
        layout: Layout::RowMajor,
    };
    let x_param = ChainInput::Param(ChainParamId::new(0));
    let stages = vec![
        (Arc::new(mean.finish().unwrap()), vec![x_param]),
        (
            Arc::new(centred.finish().unwrap()),
            vec![x_param, ChainInput::Stage(ChainStageId::new(0))],
        ),
    ];
    Arc::new(ComputeChain::new(std::iter::once(param).collect(), stages).unwrap())
}

#[test]
fn a_chain_is_tuned_as_one_task_whose_records_replay() {
    let workload = Workload::Chain(centring());
    let measurer = ModelOnly::new(Roofline::new(RATES, *target().limits()));
    let model = LearnedModel::new(*target().limits(), Boosting::DEFAULT);
    let tuning = Tuning { trials: 6, round: 3, seed: 1 };
    let mut tuner = Tuner::new(tasks([workload.clone()]), (target(), measurer), model, tuning);

    let mut records = Vec::new();
    tuner
        .tune(|report| {
            records.extend(report.records);
            Ok::<(), Infallible>(())
        })
        .unwrap();

    // Blocks wider than the row's 256 columns split it as 256 do, so their
    // traces are measured once.
    let traces: HashSet<&str> = records.iter().map(|record| record.trace.as_str()).collect();
    assert_eq!(traces.len(), records.len());
    assert!(records.len() >= 4, "{records:?}");
    for record in &records {
        assert_eq!(record.key, workload.key());
        assert!(record.replay(&workload, &target()).is_ok(), "{}", record.trace);
    }
}
