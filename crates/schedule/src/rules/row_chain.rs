//! A chain whose root reads its other stages' outputs row by row, as a
//! normalisation reads its statistics: each row of the root across a warp
//! or more of a block's threads, a block taking one row or several, and
//! every other stage computed at the block's rows and spread across the
//! same threads, so a row's statistics are summed in the block that uses
//! them, as MetaSchedule's cross-thread reduction places a row's reduction
//! in its consumer's block.

use super::reduction::by_kind;
use super::{THREADS, bind, fused, split_by};
use crate::rule::{ROW_CHAIN, RuleError, values};
use crate::space::{Knob, Point, SearchSpace};
use ptxc_core::Idx;
use ptxc_loop::{
    AttachError, ChainInput, ChainSchedule, ChainScheduleError, ChainStageId, ComputeChain,
    ComputeDef, IndexVar, IterKind, IterVarId, LoopId, Open, Primitive, Schedule, ScheduleError,
    TensorExpr, TensorParamId, ThreadAxis, Validated,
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

/// The most columns of a row one lane computes, its loop over them
/// unrolled so their loads issue together rather than one after another.
const LANE_COLUMNS: u64 = 8;

/// The rows a block takes when each row is one warp's. An Ada SM holds at
/// most 24 blocks, so blocks of one warp fill half its 1536 threads; two
/// fill them all, and measured fastest on BERT-base's softmax and layer
/// norm, where four and eight gained nothing.
const WARP_ROWS_PER_BLOCK: u64 = 2;

/// The rows a block may take, one per `threadIdx.y`.
const ROWS_PER_BLOCK: Knob = Knob { name: "rows_per_block", values: &[1, 2, 4, 8] };

/// How a row chain's rows map to threads: each row across
/// `threads_per_row` threads on `threadIdx.x`, and `rows_per_block` rows
/// to a block on `threadIdx.y`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RowTiling {
    threads_per_row: u64,
    rows_per_block: u64,
}

impl RowTiling {
    /// The tiling for `rows` with no tuning record, as ONNX Runtime's and
    /// Apex's softmax and layer norm size their rows: the fewest whole warps
    /// that leave each lane `LANE_COLUMNS` or fewer, and several rows to a
    /// block where a row is one warp's and they divide the innermost row
    /// axis, since a block's rows may not run past it.
    fn for_rows(Rows { innermost, columns }: Rows, target: &Target) -> Self {
        let warp = u64::from(target.limits().warp_size.get());
        let most = u64::from(target.limits().block.threads.get());
        let threads_per_row = columns.div_ceil(LANE_COLUMNS).next_power_of_two().clamp(warp, most);
        let shares_blocks =
            threads_per_row == warp && innermost.is_multiple_of(WARP_ROWS_PER_BLOCK);
        let rows_per_block = if shares_blocks { WARP_ROWS_PER_BLOCK } else { 1 };
        Self { threads_per_row, rows_per_block }
    }
}

/// A row chain's knobs: its rows' threads and its blocks' rows.
pub(crate) fn chain_space() -> SearchSpace {
    SearchSpace::new(vec![THREADS, ROWS_PER_BLOCK])
}

/// The point of `chain_space` `chain` takes with no tuning record.
pub(crate) fn default_chain_point(chain: &ComputeChain, target: &Target) -> Point {
    let RowTiling { threads_per_row, rows_per_block } = default_tiling(chain, target);
    Point::new(vec![threads_per_row, rows_per_block])
}

/// The schedule `chain` gets with no tuning record, validated for
/// `target`.
pub fn default_chain_schedule(
    chain: &Arc<ComputeChain>,
    target: &Target,
) -> Result<ChainSchedule<Validated>, ChainRuleError> {
    row_chain(chain, default_tiling(chain, target), target)
}

/// The schedule `point` of `chain_space` gives `chain`, validated for
/// `target`.
pub(crate) fn chain_at_point(
    chain: &Arc<ComputeChain>,
    point: &Point,
    target: &Target,
) -> Result<ChainSchedule<Validated>, RuleError> {
    let [threads_per_row, rows_per_block] = values(ROW_CHAIN, &chain_space(), point)?;
    Ok(row_chain(chain, RowTiling { threads_per_row, rows_per_block }, target)?)
}

/// The extents of a chain root's rows that its tiling depends on.
#[derive(Clone, Copy, Debug)]
struct Rows {
    /// The extent of the innermost row axis, which a block's rows split.
    innermost: u64,
    /// The elements of each row.
    columns: u64,
}

/// `RowTiling::for_rows` for the rows of `chain`'s root.
fn default_tiling(chain: &ComputeChain, target: &Target) -> RowTiling {
    let root = &chain.stages()[chain.root()];
    let rows = row_axes(root.compute(), root.inputs().iter().copied());
    let axes = root.compute().iter_vars();
    let innermost = rows.last().map_or(1, |&axis| axes[axis].extent.get());
    let columns = axes
        .iter_enumerated()
        .filter(|&(axis, iter)| iter.kind == IterKind::Spatial && !rows.contains(&axis))
        .map(|(_, iter)| iter.extent.get())
        .product();
    RowTiling::for_rows(Rows { innermost, columns }, target)
}

/// `chain` scheduled as `tiling` maps its root's rows to threads, every
/// other stage computed at the block's rows and spread across the same
/// threads, validated for `target`.
fn row_chain(
    chain: &Arc<ComputeChain>,
    tiling: RowTiling,
    target: &Target,
) -> Result<ChainSchedule<Validated>, ChainRuleError> {
    let root_id = chain.root();
    let root = chain.stages()[root_id].compute();
    let rows = row_axes(root, chain.stages()[root_id].inputs().iter().copied());
    let mut schedule = Schedule::new(Arc::clone(root));
    let block = rows_per_block(&mut schedule, &rows, tiling)?;
    let mut scheduled = ChainSchedule::new(Arc::clone(chain), schedule)?;
    for stage in (0..root_id.index()).rev().map(ChainStageId::new) {
        across_threads(scheduled.compute_at(stage, block)?, tiling)?;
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

/// The root's `rows` loops fused, outside its other spatial loops fused;
/// the rows split onto `blockIdx.x` and `threadIdx.y` and the columns
/// across `threadIdx.x`, as `tiling` says. Returns the blocks' loop.
fn rows_per_block(
    schedule: &mut Schedule<Open>,
    rows: &BTreeSet<IterVarId>,
    tiling: RowTiling,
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
    let blocks = block_rows(schedule, row_loops, tiling.rows_per_block)?;
    let block = fused(schedule, &blocks)?.ok_or(ChainRuleError::NoRows)?;
    bind(schedule, block, ThreadAxis::BlockX)?;
    let columns = fused(schedule, &column_loops)?.ok_or(ChainRuleError::NoRows)?;
    across(schedule, columns, tiling.threads_per_row)?;
    Ok(block)
}

/// The loops whose iterations are a block each: `row_loops`, the
/// innermost split so `rows_per_block` consecutive rows along it go to
/// `threadIdx.y`, keeping each block's rows an affine range of one axis.
fn block_rows(
    schedule: &mut Schedule<Open>,
    mut row_loops: Vec<LoopId>,
    rows_per_block: u64,
) -> Result<Vec<LoopId>, ChainRuleError> {
    let Some(&innermost) = row_loops.last() else { return Ok(row_loops) };
    if rows_per_block > 1
        && let Some([outer, rows]) = split_by(schedule, innermost, rows_per_block)?
    {
        bind(schedule, rows, ThreadAxis::ThreadY)?;
        let _innermost = row_loops.pop();
        row_loops.push(outer);
    }
    Ok(row_loops)
}

/// A stage's loops at a block's rows: its rows across the block's rows
/// and its reduction fused across each row's threads, or, reducing
/// nothing, its spatial loops fused across a row's threads, which leaves
/// a block of several rows refused by validation.
fn across_threads(schedule: &mut Schedule<Open>, tiling: RowTiling) -> Result<(), ChainRuleError> {
    let (spatial, reduced) = by_kind(schedule);
    if reduced.is_empty() {
        let Some(work) = fused(schedule, &spatial)? else { return Ok(()) };
        return across(schedule, work, tiling.threads_per_row);
    }
    if tiling.rows_per_block > 1
        && let Some(rows) = fused(schedule, &spatial)?
    {
        bind(schedule, rows, ThreadAxis::ThreadY)?;
    }
    let Some(work) = fused(schedule, &reduced)? else { return Ok(()) };
    across(schedule, work, tiling.threads_per_row)
}

/// `id` split so `threads` threads on `threadIdx.x` take consecutive
/// iterations, each thread's unrolled where it takes `LANE_COLUMNS` or
/// fewer.
fn across(schedule: &mut Schedule<Open>, id: LoopId, threads: u64) -> Result<(), ChainRuleError> {
    let Some([each, lanes]) = split_by(schedule, id, threads)? else { return Ok(()) };
    bind(schedule, lanes, ThreadAxis::ThreadX)?;
    let columns = schedule.loops().loops()[each].extent.get();
    if (2..=LANE_COLUMNS).contains(&columns) {
        schedule.apply(Primitive::Unroll { loop_: each })?;
    }
    Ok(())
}
