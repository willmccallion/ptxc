//! A chain whose root reads its other stages' outputs row by row, as a
//! normalisation reads its statistics: one block per row of the root, its
//! threads along the row, and every other stage computed at the row's loop
//! and spread across the same threads, so a row's statistics are summed in
//! the block that uses them, as MetaSchedule's cross-thread reduction
//! places a row's reduction in its consumer's block.

use super::reduction::by_kind;
use super::{BLOCK_THREADS, bind, fused, split_by};
use ptxc_core::Idx;
use ptxc_loop::{
    AttachError, ChainInput, ChainSchedule, ChainScheduleError, ChainStageId, ComputeChain,
    ComputeDef, IndexVar, IterVarId, LoopId, Open, Primitive, Schedule, ScheduleError, TensorExpr,
    TensorParamId, ThreadAxis, Validated,
};
use ptxc_target::Target;
use std::collections::BTreeSet;
use std::sync::Arc;
use thiserror::Error;

/// Why a chain has no row schedule.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ChainRuleError {
    /// The root reads no other stage along some of its axes and not along
    /// others, so it has no rows to give blocks.
    #[error("the chain's root does not read its stages row by row")]
    NoRows,
    /// A step of the schedule does not apply.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    /// A stage cannot be computed at the row's loop.
    #[error(transparent)]
    Attach(#[from] AttachError),
    /// The chain's schedule does not validate.
    #[error(transparent)]
    Chain(#[from] ChainScheduleError),
}

/// The schedule `chain` gets with no tuning record, validated for
/// `target`: `row_chain` with blocks of `BLOCK_THREADS` threads.
pub fn default_chain_schedule(
    chain: &Arc<ComputeChain>,
    target: &Target,
) -> Result<ChainSchedule<Validated>, ChainRuleError> {
    row_chain(chain, BLOCK_THREADS, target)
}

/// `chain` scheduled a block per row of its root, `threads` threads along
/// the row, every other stage computed at the row and spread across the
/// same threads, validated for `target`.
pub(crate) fn row_chain(
    chain: &Arc<ComputeChain>,
    threads: u64,
    target: &Target,
) -> Result<ChainSchedule<Validated>, ChainRuleError> {
    let root_id = chain.root();
    let root = chain.stages()[root_id].compute();
    let rows = row_axes(root, chain.stages()[root_id].inputs().iter().copied());
    let mut schedule = Schedule::new(Arc::clone(root));
    let row = block_per_row(&mut schedule, &rows, threads)?;
    let mut scheduled = ChainSchedule::new(Arc::clone(chain), schedule)?;
    for stage in (0..root_id.index()).rev().map(ChainStageId::new) {
        across_threads(scheduled.compute_at(stage, row)?, threads)?;
    }
    Ok(scheduled.validate(target)?)
}

/// The root's spatial axes it reads other stages' outputs along: the axes
/// the variables of those loads' indices are.
fn row_axes(root: &ComputeDef, sources: impl Iterator<Item = ChainInput>) -> BTreeSet<IterVarId> {
    let staged: Vec<TensorParamId> = sources
        .enumerate()
        .filter(|(_, source)| matches!(source, ChainInput::Stage(_)))
        .map(|(input, _)| TensorParamId::new(input))
        .collect();
    let mut rows = BTreeSet::new();
    for output in root.outputs() {
        collect_rows(root, &output.expr, &staged, &mut rows);
    }
    rows
}

/// Adds to `rows` the axes `expr`'s loads of `staged` inputs index.
fn collect_rows(
    root: &ComputeDef,
    expr: &TensorExpr,
    staged: &[TensorParamId],
    rows: &mut BTreeSet<IterVarId>,
) {
    if let TensorExpr::Load { tensor, index, .. } = expr
        && staged.contains(tensor)
    {
        for &part in index {
            for var in root.exprs().vars(part) {
                if let IndexVar::Iter(axis) = root.vars()[var] {
                    let _new = rows.insert(axis);
                }
            }
        }
    }
    for operand in expr.operands() {
        collect_rows(root, operand, staged, rows);
    }
}

/// The root's `rows` loops fused onto `blockIdx.x`, outside its other
/// spatial loops fused and split across `threads` threads; returns the
/// rows' loop.
fn block_per_row(
    schedule: &mut Schedule<Open>,
    rows: &BTreeSet<IterVarId>,
    threads: u64,
) -> Result<LoopId, ChainRuleError> {
    let tree = schedule.loops();
    let axis_loops: Vec<(IterVarId, LoopId)> = schedule
        .compute()
        .iter_vars()
        .ids()
        .filter_map(|axis| tree.loop_of(axis).map(|found| (axis, found)))
        .collect();
    let (row_loops, column_loops): (Vec<_>, Vec<_>) =
        axis_loops.iter().partition(|(axis, _)| rows.contains(axis));
    let row_loops: Vec<LoopId> = row_loops.iter().map(|&(_, found)| found).collect();
    let column_loops: Vec<LoopId> = column_loops.iter().map(|&(_, found)| found).collect();
    let order = [&row_loops[..], &column_loops[..]].concat();
    if order != schedule.loops().nest() {
        schedule.apply(Primitive::Reorder { order })?;
    }
    let row = fused(schedule, &row_loops)?.ok_or(ChainRuleError::NoRows)?;
    bind(schedule, row, ThreadAxis::BlockX)?;
    let columns = fused(schedule, &column_loops)?.ok_or(ChainRuleError::NoRows)?;
    across(schedule, columns, threads)?;
    Ok(row)
}

/// A stage's loops at a row: its reduction fused and split across the
/// row's `threads` threads, or, reducing nothing, its spatial loops so.
fn across_threads(schedule: &mut Schedule<Open>, threads: u64) -> Result<(), ChainRuleError> {
    let (spatial, reduced) = by_kind(schedule);
    let work = if reduced.is_empty() { spatial } else { reduced };
    let Some(work) = fused(schedule, &work)? else { return Ok(()) };
    across(schedule, work, threads)
}

/// `id` split so `threads` threads on `threadIdx.x` take consecutive
/// iterations.
fn across(schedule: &mut Schedule<Open>, id: LoopId, threads: u64) -> Result<(), ChainRuleError> {
    let Some([_, lanes]) = split_by(schedule, id, threads)? else { return Ok(()) };
    Ok(bind(schedule, lanes, ThreadAxis::ThreadX)?)
}
