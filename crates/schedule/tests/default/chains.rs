//! The default schedule of a chain: a block per few rows of its root, the
//! stages it reads computed at the block's rows across each row's threads.

use crate::shape;
use ptxc_core::{
    DType, Dim, ElementCount, HostTensor, Idx, IndexVec, Layout, Microseconds, TensorData,
};
use ptxc_loop::{
    BinaryOp, ChainInput, ChainParamId, ChainScheduleError, ChainStageId, ComputeBuilder,
    ComputeChain, ComputeDef, ComputeName, ReduceOp, TensorExpr, TensorName, TensorParam, VarName,
    print_chain_trace, print_kernel,
};
use ptxc_schedule::{
    ChainRuleError, Point, Sketch, StaleReason, TuningRecord, TuningRecords, Workload,
    default_chain_schedule,
};
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::golden;
use std::sync::Arc;

const ROWS: u64 = 8;

/// `mean[r] = sum over c of x[r, c] / columns`.
fn row_mean(columns: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("mean"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[ROWS, columns]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
    let (axis, column) = compute.reduce_axis(VarName::new("c"), Dim::new(columns));
    let body = Box::new(TensorExpr::load(x, vec![row, column]));
    let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body };
    compute.output(TensorName::new("mean"), sum);
    Arc::new(compute.finish().unwrap())
}

/// `y[r, c] = x[r, c] - mean[r]`, or `y[r, c] = x[r, c] - mean[r, c]`
/// where the mean is per element.
fn centered(columns: u64, mean_dims: &[u64], per_element: bool) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("centered"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[ROWS, columns]));
    let mean = compute.input(TensorName::new("mean"), DType::F32, shape(mean_dims));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
    let (_, column) = compute.spatial(VarName::new("c"), Dim::new(columns));
    let mean_index = if per_element { vec![row, column] } else { vec![row] };
    let centred = TensorExpr::Binary(
        BinaryOp::Sub,
        Box::new(TensorExpr::load(x, vec![row, column])),
        Box::new(TensorExpr::load(mean, mean_index)),
    );
    compute.output(TensorName::new("y"), centred);
    Arc::new(compute.finish().unwrap())
}

/// `stages` reading the kernel's one input `x`, of `columns` columns, and
/// each other.
fn chain(columns: u64, stages: Vec<(Arc<ComputeDef>, Vec<ChainInput>)>) -> Arc<ComputeChain> {
    let x = TensorParam {
        name: TensorName::new("x"),
        dtype: DType::F32,
        shape: shape(&[ROWS, columns]),
        layout: Layout::RowMajor,
    };
    let params: IndexVec<ChainParamId, TensorParam> = std::iter::once(x).collect();
    Arc::new(ComputeChain::new(params, stages).unwrap())
}

fn x() -> ChainInput {
    ChainInput::Param(ChainParamId::new(0))
}

fn first_stage() -> ChainInput {
    ChainInput::Stage(ChainStageId::new(0))
}

fn centring(columns: u64) -> Arc<ComputeChain> {
    let stages = vec![
        (row_mean(columns), vec![x()]),
        (centered(columns, &[ROWS], false), vec![x(), first_stage()]),
    ];
    chain(columns, stages)
}

#[test]
fn a_row_statistic_is_summed_by_the_block_of_the_row_that_reads_it() {
    let target = preset(SmVersion::SM_89).unwrap();

    let schedule = default_chain_schedule(&centring(768), &target).unwrap();

    let text = [print_chain_trace(&schedule), print_kernel(&schedule.lower())].join("\n");
    golden::check("row_chain.txt", &text).unwrap();
}

#[test]
fn a_row_one_warp_covers_shares_its_block_with_the_next_row() {
    let target = preset(SmVersion::SM_89).unwrap();

    let schedule = default_chain_schedule(&centring(64), &target).unwrap();

    let text = [print_chain_trace(&schedule), print_kernel(&schedule.lower())].join("\n");
    golden::check("row_chain_two_rows.txt", &text).unwrap();
    let launch = schedule.lower().launch();
    assert_eq!([launch.block[0].get(), launch.block[1].get()], [32, 2]);
    assert_eq!(launch.grid[0].get(), u32::try_from(ROWS / 2).unwrap());
}

#[test]
fn rows_a_block_cannot_take_two_at_a_time_take_a_block_each() {
    let target = preset(SmVersion::SM_89).unwrap();

    let schedule = default_chain_schedule(&ptxc_testkit::chains::centring([7, 64]), &target);

    let launch = schedule.unwrap().lower().launch();
    assert_eq!([launch.block[0].get(), launch.block[1].get()], [32, 1]);
    assert_eq!(launch.grid[0].get(), 7);
}

#[test]
fn a_long_row_takes_whole_warps_enough_for_eight_columns_a_lane() {
    let target = preset(SmVersion::SM_89).unwrap();

    let schedule = default_chain_schedule(&centring(768), &target).unwrap();

    let launch = schedule.lower().launch();
    assert_eq!([launch.block[0].get(), launch.block[1].get()], [128, 1]);
    assert_eq!(launch.grid[0].get(), u32::try_from(ROWS).unwrap());
}

/// Each row of `[rows, columns]` small integers less its sum, exact in f32.
fn centred_rows([rows, columns]: [u64; 2]) -> (HostTensor, Vec<f32>) {
    let width = usize::try_from(columns).unwrap();
    let x: Vec<f32> =
        (0..rows * columns).map(|at| f32::from(u8::try_from(at % 13).unwrap())).collect();
    let sums: Vec<f32> = x.chunks(width).map(|row| row.iter().sum()).collect();
    let centred = x.iter().enumerate().map(|(at, value)| value - sums[at / width]).collect();
    (HostTensor::new(shape(&[rows, columns]), x.into()).unwrap(), centred)
}

#[test]
fn every_point_of_a_chain_takes_each_row_s_sum_from_it_or_is_rejected() {
    let target = preset(SmVersion::SM_89).unwrap();
    let workload = Workload::Chain(ptxc_testkit::chains::centring([7, 40]));
    let sketch = workload.sketches(&target).swap_remove(0);
    let (input, expected) = centred_rows([7, 40]);
    let mut ran = Vec::new();
    for threads in [32, 64, 128, 256, 512, 1024] {
        for rows_per_block in [1, 2, 4, 8] {
            let point = Point::new(vec![threads, rows_per_block]);
            let Ok(sketched) = sketch.sketched(&point, &target) else { continue };
            let outputs = ptxc_loop::run(&sketched.kernel, std::slice::from_ref(&input)).unwrap();
            let TensorData::F32(actual) = outputs[0].data() else { panic!("{outputs:?}") };
            assert_eq!(actual[..], expected[..], "{point}");
            ran.push(rows_per_block);
        }
    }
    // Two and four rows a block would read past the seventh row; eight
    // takes all seven.
    assert_eq!(ran, [1, 8].repeat(6));
}

#[test]
fn a_root_reading_its_stages_along_every_axis_has_no_rows() {
    let target = preset(SmVersion::SM_89).unwrap();
    let doubled = |columns| {
        let mut compute = ComputeBuilder::new(ComputeName::new("copy"));
        let x = compute.input(TensorName::new("x"), DType::F32, shape(&[ROWS, columns]));
        let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
        let (_, column) = compute.spatial(VarName::new("c"), Dim::new(columns));
        compute.output(TensorName::new("copy"), TensorExpr::load(x, vec![row, column]));
        Arc::new(compute.finish().unwrap())
    };
    let stages =
        vec![(doubled(16), vec![x()]), (centered(16, &[ROWS, 16], true), vec![x(), first_stage()])];

    let refused = default_chain_schedule(&chain(16, stages), &target).unwrap_err();

    assert_eq!(refused, ChainRuleError::NoRows);
}

#[test]
fn a_reducing_root_is_refused_by_validation() {
    let target = preset(SmVersion::SM_89).unwrap();
    let mut compute = ComputeBuilder::new(ComputeName::new("total"));
    let mean = compute.input(TensorName::new("mean"), DType::F32, shape(&[ROWS]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
    let (axis, _) = compute.reduce_axis(VarName::new("k"), Dim::new(4));
    let body = Box::new(TensorExpr::load(mean, vec![row]));
    compute.output(
        TensorName::new("total"),
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body },
    );
    let stages =
        vec![(row_mean(16), vec![x()]), (Arc::new(compute.finish().unwrap()), vec![first_stage()])];

    let refused = default_chain_schedule(&chain(16, stages), &target).unwrap_err();

    assert_eq!(refused, ChainRuleError::Chain(ChainScheduleError::RootReduces));
}

#[test]
fn a_chain_s_one_sketch_takes_its_block_s_threads_from_the_point() {
    let target = preset(SmVersion::SM_89).unwrap();
    let chain = centring(768);
    let workload = Workload::Chain(Arc::clone(&chain));

    let sketches = workload.sketches(&target);
    let [sketch] = &sketches[..] else { panic!("{sketches:?}") };
    let default = sketch.sketched(&sketch.default_point(&target), &target).unwrap();
    let narrow = sketch.sketched(&Point::new(vec![128, 1]), &target).unwrap();

    assert_eq!(sketch.rule(), "row_chain");
    let schedule = default_chain_schedule(&chain, &target).unwrap();
    assert_eq!(default.trace, print_chain_trace(&schedule));
    assert_eq!(narrow.kernel.launch().block[0].get(), 128);
    assert_eq!(workload.longest_reduction(), ElementCount::new(768));
}

#[test]
fn a_chain_s_record_replays_and_one_that_does_not_is_stale() {
    let target = preset(SmVersion::SM_89).unwrap();
    let workload = Workload::Chain(centring(768));
    let sketch = workload.sketches(&target).swap_remove(0);
    let trace = sketch.sketched(&Point::new(vec![512, 1]), &target).unwrap().trace;
    let record = |trace: &str| TuningRecord {
        key: workload.key(),
        target: SmVersion::SM_89,
        trace: trace.to_owned(),
        latency: Microseconds::new(1.0),
    };
    let mut tuned = TuningRecords::new();
    tuned.insert(record(&trace));
    let mut broken = TuningRecords::new();
    broken.insert(record("root\n  unroll %nowhere\n"));

    let kernel = tuned.kernel(&workload, &target).unwrap().unwrap();
    let stale = broken.kernel(&workload, &target).unwrap().unwrap_err();

    assert_eq!(kernel.launch().block[0].get(), 512);
    assert!(matches!(stale.reason, StaleReason::Replay(_)), "{stale}");
}

#[test]
fn a_workload_reads_its_stage_s_inputs_or_its_chain_s_parameters() {
    let stage = Workload::Stage(centered(16, &[ROWS], false));
    let chain = Workload::Chain(centring(16));

    let names = |workload: &Workload| -> Vec<String> {
        workload.inputs().iter().map(|input| input.name.to_string()).collect()
    };

    assert_eq!(names(&stage), ["x", "mean"]);
    assert_eq!(names(&chain), ["x"]);
}

#[test]
fn a_stage_s_sketches_are_its_default_rule_s_then_each_other_rule_s_once() {
    let target = preset(SmVersion::SM_89).unwrap();
    let compute = row_mean(768);

    let rules: Vec<&str> =
        Workload::Stage(Arc::clone(&compute)).sketches(&target).iter().map(Sketch::rule).collect();

    let default = ptxc_schedule::default_sketch(&compute, &target).rule();
    let mut every: Vec<&str> =
        ptxc_schedule::sketches(&compute, &target).iter().map(Sketch::rule).collect();
    every.retain(|&rule| rule != default);
    assert_eq!(rules, [vec![default], every].concat());
    assert!(rules.len() > 1, "{rules:?}");
}
