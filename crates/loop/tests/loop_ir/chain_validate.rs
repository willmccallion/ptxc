//! A chain's schedule checked against a target: the stages run together on
//! the root's block, and each stage's own schedule validates.

use crate::chain::{centered, mean, params, row_mean, x};
use crate::compute_at::{centering, rooted};
use crate::interp::target;
use ptxc_core::{ByteSize, Dim, Idx};
use ptxc_loop::{
    ChainSchedule, ChainScheduleError, ChainStageId, ComputeChain, LoopId, Open, Primitive,
    Schedule, ScheduleError, SplitFactor, TensorParamId, ThreadAxis, VarName,
};
use std::sync::Arc;

/// Threads along a row's columns, splitting them in 2 steps of 3.
pub(crate) const LANES: u64 = 3;

pub(crate) fn bind(schedule: &mut Schedule<Open>, loop_: LoopId, axis: ThreadAxis) {
    schedule.apply(Primitive::Bind { loop_, axis }).unwrap();
}

/// Splits `schedule`'s loop at `position` in its nest into steps and
/// `LANES` lanes, and returns the two parts.
pub(crate) fn split_lanes(schedule: &mut Schedule<Open>, position: usize) -> [LoopId; 2] {
    let found = schedule.loops().nest()[position];
    let parts = schedule.split(found, vec![SplitFactor::new(LANES).unwrap()]).unwrap();
    [parts[0], parts[1]]
}

/// The centring chain's root on one block per row, `LANES` threads
/// along its columns, and the loop of the row.
fn block_per_row() -> (ChainSchedule<Open>, LoopId) {
    rooted(&centering(), |root| {
        let row = root.loops().nest()[0];
        bind(root, row, ThreadAxis::BlockX);
        let [_, lanes] = split_lanes(root, 1);
        bind(root, lanes, ThreadAxis::ThreadX);
        row
    })
}

/// `schedule`, the mean's, summing each row across `LANES` threads.
pub(crate) fn sum_across_lanes(schedule: &mut Schedule<Open>) {
    let [_, lanes] = split_lanes(schedule, 1);
    bind(schedule, lanes, ThreadAxis::ThreadX);
}

fn mean_stage() -> ChainStageId {
    ChainStageId::new(0)
}

#[test]
fn a_row_statistic_summed_by_the_row_s_block_validates() {
    let (mut chain, row) = block_per_row();
    sum_across_lanes(chain.compute_at(mean_stage(), row).unwrap());

    let validated = chain.validate(&target()).unwrap();

    let [mean] = validated.attached() else { panic!("one stage is attached") };
    assert_eq!((mean.stage(), mean.region()), (mean_stage(), &[Dim::new(1)][..]));
}

#[test]
fn every_stage_but_the_root_is_computed_at_a_loop() {
    let (chain, _) = block_per_row();

    let refused = chain.validate(&target()).unwrap_err();

    assert_eq!(refused, ChainScheduleError::NotAttached(mean_stage()));
}

#[test]
fn a_stage_inside_a_thread_or_vector_loop_of_the_root_is_refused() {
    let (mut threaded, _) = block_per_row();
    let lanes = threaded.root().loops().nest()[2];
    let (mut vectored, pair) = rooted(&centering(), |root| {
        let columns = root.loops().nest()[1];
        let pair = root.split(columns, vec![SplitFactor::new(2).unwrap()]).unwrap()[1];
        root.apply(Primitive::Vectorize { loop_: pair }).unwrap();
        pair
    });

    sum_across_lanes(threaded.compute_at(mean_stage(), lanes).unwrap());
    let _mean = vectored.compute_at(mean_stage(), pair).unwrap();

    let inside = |inside| ChainScheduleError::InsideThreads { stage: mean_stage(), inside };
    assert_eq!(threaded.validate(&target()).unwrap_err(), inside(lanes));
    assert_eq!(vectored.validate(&target()).unwrap_err(), inside(pair));
}

#[test]
fn a_stage_binds_no_block_axis_and_the_root_s_threads() {
    let (mut blocked, row) = block_per_row();
    let (mut alone, single) = block_per_row();

    let mean = blocked.compute_at(mean_stage(), row).unwrap();
    sum_across_lanes(mean);
    let region_row = mean.loops().nest()[0];
    bind(mean, region_row, ThreadAxis::BlockY);
    let _serial = alone.compute_at(mean_stage(), single).unwrap();

    let stage = mean_stage();
    assert_eq!(
        blocked.validate(&target()).unwrap_err(),
        ChainScheduleError::BlockBound { stage, axis: ThreadAxis::BlockY }
    );
    let (threads, root) = (Dim::new(1), Dim::new(LANES));
    assert_eq!(
        alone.validate(&target()).unwrap_err(),
        ChainScheduleError::Threads { stage, axis: ThreadAxis::ThreadX, threads, root }
    );
}

#[test]
fn a_stage_staging_an_input_is_refused_and_so_is_such_a_root() {
    let x = TensorParamId::new(0);
    let (mut staged, row) = block_per_row();
    let mean = staged.compute_at(mean_stage(), row).unwrap();
    sum_across_lanes(mean);
    let region_row = mean.loops().nest()[0];
    mean.apply(Primitive::CacheRead { tensor: x, at: region_row }).unwrap();
    let (mut staging_root, root_row) = rooted(&centering(), |root| {
        let row = root.loops().nest()[0];
        root.apply(Primitive::CacheRead { tensor: x, at: row }).unwrap();
        row
    });
    let _mean = staging_root.compute_at(mean_stage(), root_row).unwrap();

    assert_eq!(staged.validate(&target()).unwrap_err(), ChainScheduleError::NotPlain(mean_stage()));
    assert_eq!(
        staging_root.validate(&target()).unwrap_err(),
        ChainScheduleError::NotPlain(ChainStageId::new(1))
    );
}

#[test]
fn a_stage_whose_own_schedule_does_not_validate_is_refused() {
    let (mut chain, row) = block_per_row();
    let mean = chain.compute_at(mean_stage(), row).unwrap();
    let [steps, lanes] = split_lanes(mean, 1);
    bind(mean, lanes, ThreadAxis::ThreadX);
    let region_row = mean.loops().nest()[0];
    mean.apply(Primitive::Reorder { order: vec![steps, region_row, lanes] }).unwrap();

    let refused = chain.validate(&target()).unwrap_err();

    let error = ScheduleError::SpatialInsideCrossThread(VarName::new("r"));
    assert_eq!(refused, ChainScheduleError::Stage { stage: mean_stage(), error });
}

/// The centring chain over `rows` rows, its root's columns outside its
/// rows, and every row's mean computed at the columns' loop.
fn all_rows_at_once(rows: u64) -> ChainSchedule<Open> {
    let stages = vec![(row_mean(rows), vec![x()]), (centered(rows), vec![x(), mean()])];
    let chain = Arc::new(ComputeChain::new(params(rows), stages).unwrap());
    let (mut chain, columns) = rooted(&chain, |root| {
        let order = root.loops().nest().iter().rev().copied().collect();
        root.apply(Primitive::Reorder { order }).unwrap();
        root.loops().nest()[0]
    });
    let _mean = chain.compute_at(mean_stage(), columns).unwrap();
    chain
}

#[test]
fn regions_fill_at_most_the_shared_memory_a_block_has() {
    let limit = target().limits().block.smem;
    let rows = u64::from(limit.get()) / 4;

    let filling = all_rows_at_once(rows).validate(&target());
    let past = all_rows_at_once(rows + 1).validate(&target()).unwrap_err();

    assert!(filling.is_ok(), "{:?}", filling.err());
    let bytes = ByteSize::new(4 * (rows + 1));
    assert_eq!(past, ChainScheduleError::SharedTooLarge { bytes, limit });
}
