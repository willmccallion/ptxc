//! Stages computed at a loop of their chain's root: the region each covers,
//! and the placements refused.

use crate::chain::{COLUMNS, ROWS, centered, mean, params, row_mean, x};
use crate::compute_build::{binary, f32_const, load, shape};
use ptxc_core::{DType, Dim, Idx};
use ptxc_loop::{
    AttachError, BinaryOp, ChainInput, ChainSchedule, ChainStageId, ComputeBuilder, ComputeChain,
    ComputeDef, ComputeName, LoopId, Open, ReduceOp, Schedule, SplitFactor, TensorExpr, TensorName,
    VarName,
};
use std::sync::Arc;

/// `var[r] = sum over c of (x[r, c] - mean[r])^2 / COLUMNS`.
pub(crate) fn row_variance() -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("variance"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[ROWS, COLUMNS]));
    let mean = compute.input(TensorName::new("mean"), DType::F32, shape(&[ROWS]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
    let (axis, column) = compute.reduce_axis(VarName::new("c"), Dim::new(COLUMNS));
    let centred = || binary(BinaryOp::Sub, load(x, &[row, column]), load(mean, &[row]));
    let sum = TensorExpr::Reduce {
        op: ReduceOp::Sum,
        axes: vec![axis],
        body: Box::new(binary(BinaryOp::Mul, centred(), centred())),
    };
    compute.output(TensorName::new("var"), binary(BinaryOp::Div, sum, f32_const(6.0)));
    Arc::new(compute.finish().unwrap())
}

/// `y[r, c] = (x[r, c] - mean[r]) / var[r]`.
pub(crate) fn normalized() -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("normalized"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[ROWS, COLUMNS]));
    let mean = compute.input(TensorName::new("mean"), DType::F32, shape(&[ROWS]));
    let var = compute.input(TensorName::new("var"), DType::F32, shape(&[ROWS]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
    let (_, column) = compute.spatial(VarName::new("c"), Dim::new(COLUMNS));
    let centred = binary(BinaryOp::Sub, load(x, &[row, column]), load(mean, &[row]));
    compute.output(TensorName::new("y"), binary(BinaryOp::Div, centred, load(var, &[row])));
    Arc::new(compute.finish().unwrap())
}

/// `y[r, s] = mean[r] - mean[s]`, reading the mean at two indices through
/// one input, or through two when `inputs` is 2.
fn pairs(inputs: usize) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("pairs"));
    let first = compute.input(TensorName::new("mean"), DType::F32, shape(&[ROWS]));
    let second = if inputs == 2 {
        compute.input(TensorName::new("other"), DType::F32, shape(&[ROWS]))
    } else {
        first
    };
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(ROWS));
    let (_, other) = compute.spatial(VarName::new("s"), Dim::new(ROWS));
    let difference = binary(BinaryOp::Sub, load(first, &[row]), load(second, &[other]));
    compute.output(TensorName::new("y"), difference);
    Arc::new(compute.finish().unwrap())
}

/// `y[r, s] = mean[r] - other[r + s]` over 2 by 2: two reads of the mean
/// starting at the same row, one row long and two.
fn overlapping() -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("overlapping"));
    let first = compute.input(TensorName::new("mean"), DType::F32, shape(&[ROWS]));
    let second = compute.input(TensorName::new("other"), DType::F32, shape(&[ROWS]));
    let (_, row) = compute.spatial(VarName::new("r"), Dim::new(2));
    let (_, step) = compute.spatial(VarName::new("s"), Dim::new(2));
    let ahead = compute.exprs().add(row, step);
    let difference = binary(BinaryOp::Sub, load(first, &[row]), load(second, &[ahead]));
    compute.output(TensorName::new("y"), difference);
    Arc::new(compute.finish().unwrap())
}

/// The stage computing the variance, the second.
fn variance() -> ChainInput {
    ChainInput::Stage(ChainStageId::new(1))
}

/// The mean, then the centred rows reading it.
pub(crate) fn centering() -> Arc<ComputeChain> {
    let stages = vec![(row_mean(ROWS), vec![x()]), (centered(ROWS), vec![x(), mean()])];
    Arc::new(ComputeChain::new(params(ROWS), stages).unwrap())
}

/// The mean, the variance reading it, then the rows normalized by both.
pub(crate) fn normalizing() -> Arc<ComputeChain> {
    let stages = vec![
        (row_mean(ROWS), vec![x()]),
        (row_variance(), vec![x(), mean()]),
        (normalized(), vec![x(), mean(), variance()]),
    ];
    Arc::new(ComputeChain::new(params(ROWS), stages).unwrap())
}

/// `chain`'s root scheduled by `shape`, which returns the loop to attach
/// at, and the chain schedule over it.
pub(crate) fn rooted(
    chain: &Arc<ComputeChain>,
    shape: impl FnOnce(&mut Schedule<Open>) -> LoopId,
) -> (ChainSchedule<Open>, LoopId) {
    let mut root = Schedule::new(Arc::clone(chain.stages()[chain.root()].compute()));
    let at = shape(&mut root);
    (ChainSchedule::new(Arc::clone(chain), root).unwrap(), at)
}

/// The extents of `schedule`'s loops, in nest order.
fn extents(schedule: &Schedule<Open>) -> Vec<u64> {
    let tree = schedule.loops();
    tree.nest().iter().map(|&id| tree.loops()[id].extent.get()).collect()
}

/// Splits `schedule`'s outermost loop by `factor` and returns the outer part.
fn split_rows(schedule: &mut Schedule<Open>, factor: u64) -> LoopId {
    let rows = schedule.loops().nest()[0];
    schedule.split(rows, vec![SplitFactor::new(factor).unwrap()]).unwrap()[0]
}

#[test]
fn a_row_statistic_at_the_row_loop_covers_one_row() {
    let (mut chain, at) = rooted(&centering(), |root| root.loops().nest()[0]);

    let mean = chain.compute_at(ChainStageId::new(0), at).unwrap();

    assert_eq!(extents(mean), [1, COLUMNS]);
}

#[test]
fn a_row_statistic_at_a_tile_of_rows_covers_the_tile() {
    let (mut chain, at) = rooted(&centering(), |root| split_rows(root, 2));

    let mean = chain.compute_at(ChainStageId::new(0), at).unwrap();

    assert_eq!(extents(mean), [2, COLUMNS]);
}

#[test]
fn a_row_statistic_at_the_innermost_loop_still_covers_one_row() {
    let (mut chain, at) = rooted(&centering(), |root| root.loops().nest()[1]);

    let mean = chain.compute_at(ChainStageId::new(0), at).unwrap();

    assert_eq!(extents(mean), [1, COLUMNS]);
}

#[test]
fn a_stage_read_by_the_root_and_an_attached_stage_covers_what_both_read() {
    let (mut chain, at) = rooted(&normalizing(), |root| split_rows(root, 2));

    let _variance = chain.compute_at(ChainStageId::new(1), at).unwrap();
    let mean = chain.compute_at(ChainStageId::new(0), at).unwrap();

    assert_eq!(extents(mean), [2, COLUMNS]);
    let placed: Vec<_> = chain.attached().iter().map(|found| found.stage().index()).collect();
    assert_eq!(placed, [1, 0]);
}

#[test]
fn a_stage_is_placed_after_every_stage_reading_it_and_at_the_same_loop() {
    let (mut early, at) = rooted(&normalizing(), |root| root.loops().nest()[0]);
    let (mut apart, rows) = rooted(&normalizing(), |root| root.loops().nest()[0]);
    let columns = apart.root().loops().nest()[1];

    let refused = early.compute_at(ChainStageId::new(0), at).unwrap_err();
    let _variance = apart.compute_at(ChainStageId::new(1), rows).unwrap();
    let differs = apart.compute_at(ChainStageId::new(0), columns).unwrap_err();

    let (stage, reader) = (ChainStageId::new(0), ChainStageId::new(1));
    assert_eq!(refused, AttachError::ReaderNotAttached { stage, reader });
    assert_eq!(differs, AttachError::AtDiffers(TensorName::new("mean")));
}

#[test]
fn the_root_and_a_stage_placed_already_are_not_placed() {
    let (mut chain, at) = rooted(&centering(), |root| root.loops().nest()[0]);

    let root = chain.compute_at(ChainStageId::new(1), at).unwrap_err();
    let _mean = chain.compute_at(ChainStageId::new(0), at).unwrap();
    let twice = chain.compute_at(ChainStageId::new(0), at).unwrap_err();

    assert_eq!(root, AttachError::Root);
    assert_eq!(twice, AttachError::AttachedTwice(ChainStageId::new(0)));
}

#[test]
fn a_loop_split_away_is_not_in_the_root_s_nest() {
    let (mut chain, at) = rooted(&centering(), |root| {
        let rows = root.loops().nest()[0];
        let _parts = root.split(rows, vec![SplitFactor::new(2).unwrap()]).unwrap();
        rows
    });

    let refused = chain.compute_at(ChainStageId::new(0), at).unwrap_err();

    assert_eq!(refused, AttachError::NotInNest(at));
}

#[test]
fn a_root_schedule_of_another_definition_is_refused() {
    let other = Schedule::new(centered(ROWS));

    let refused = ChainSchedule::new(centering(), other).unwrap_err();

    assert_eq!(refused, AttachError::NotRootSchedule);
}

#[test]
fn a_tile_reaching_past_the_last_row_is_refused() {
    let (mut chain, at) = rooted(&centering(), |root| split_rows(root, 3));

    let refused = chain.compute_at(ChainStageId::new(0), at).unwrap_err();

    assert_eq!(refused, AttachError::Overhangs(TensorName::new("mean")));
}

#[test]
fn a_stage_read_at_two_indices_has_no_one_region() {
    let chain = |inputs| {
        let stages = vec![(row_mean(ROWS), vec![x()]), (pairs(inputs), vec![mean(); inputs])];
        Arc::new(ComputeChain::new(params(ROWS), stages).unwrap())
    };
    let (one, two) = (chain(1), chain(2));
    let (mut loaded_twice, at) = rooted(&one, |root| root.loops().nest()[0]);
    let (mut read_twice, rows) = rooted(&two, |root| root.loops().nest()[0]);

    let loads = loaded_twice.compute_at(ChainStageId::new(0), at).unwrap_err();
    let differ = read_twice.compute_at(ChainStageId::new(0), rows).unwrap_err();

    assert_eq!(loads, AttachError::Loads(TensorName::new("mean")));
    assert_eq!(differ, AttachError::RegionsDiffer(TensorName::new("mean")));
}

#[test]
fn readers_starting_at_one_row_but_reading_different_lengths_have_no_one_region() {
    let stages = vec![(row_mean(ROWS), vec![x()]), (overlapping(), vec![mean(); 2])];
    let chain = Arc::new(ComputeChain::new(params(ROWS), stages).unwrap());
    let (mut chain, at) = rooted(&chain, |root| root.loops().nest()[0]);

    let refused = chain.compute_at(ChainStageId::new(0), at).unwrap_err();

    assert_eq!(refused, AttachError::RegionsDiffer(TensorName::new("mean")));
}
