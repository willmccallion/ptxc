//! The loops a matrix product's tilings share, on CUDA cores and tensor
//! cores alike: its rows, columns and depth as one loop each, with its
//! batch loops; a loop split into parts; the block loops fused onto the
//! grid in groups of rows; and both operands staged at a reduction step
//! that is pipelined.

use super::matmul_shape::Product;
use super::{RESIDENT_GRID, bind, fused};
use crate::pipeline::stages_for;
use ptxc_core::ByteSize;
use ptxc_loop::{
    IterVarId, LoopId, LoopKind, Open, Primitive, Schedule, ScheduleError, SplitFactor, StageCount,
    Swizzle, TensorParamId, ThreadAxis, WARP_LANES,
};
use ptxc_target::Target;

/// A matrix product's loops: one each for its rows, columns and depth, the
/// spatial loops besides, in nest order, and its two operands.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct GemmLoops {
    pub(crate) row: LoopId,
    pub(crate) column: LoopId,
    pub(crate) depth: LoopId,
    pub(crate) batch: Vec<LoopId>,
    pub(crate) operands: [TensorParamId; 2],
}

/// `product`'s loops in the default nest: its axes' own loops.
pub(crate) fn product_loops(
    schedule: &Schedule<Open>,
    product: Product,
) -> Result<GemmLoops, ScheduleError> {
    let [row, column, depth] =
        [product.row, product.column, product.depth].map(|axis| own_loop(schedule, axis));
    let (row, column, depth) = (row?, column?, depth?);
    let tree = schedule.loops();
    let batch = tree
        .nest()
        .iter()
        .copied()
        .filter(|&id| tree.loops()[id].kind == LoopKind::Spatial && id != row && id != column)
        .collect();
    Ok(GemmLoops { row, column, depth, batch, operands: [product.lhs, product.rhs] })
}

/// `id` split by `factors`, its parts outermost first.
pub(super) fn parts<const PARTS: usize>(
    schedule: &mut Schedule<Open>,
    id: LoopId,
    factors: &[u64],
) -> Result<[LoopId; PARTS], ScheduleError> {
    let factors: Option<Vec<SplitFactor>> =
        factors.iter().map(|&factor| SplitFactor::new(factor)).collect();
    let split = schedule.split(id, factors.ok_or(ScheduleError::EmptySplit)?)?;
    <[LoopId; PARTS]>::try_from(split).map_err(|_| ScheduleError::EmptySplit)
}

/// The loops of an axis whose elements a warp's lanes read side by side.
pub(super) struct LaneLoops {
    /// Each lane's steps, in turn.
    pub(super) step: LoopId,
    /// The warp's lanes.
    pub(super) lane: LoopId,
    /// The run of elements a lane reads in a step, where it reads one.
    pub(super) element: Option<LoopId>,
}

/// `id` split over a warp's lanes, each taking a `run` of elements in a
/// step, or one.
pub(super) fn lane_loops(
    schedule: &mut Schedule<Open>,
    id: LoopId,
    run: Option<u64>,
) -> Result<LaneLoops, ScheduleError> {
    let lanes = u64::from(WARP_LANES);
    let Some(run) = run else {
        let [step, lane] = parts(schedule, id, &[lanes])?;
        return Ok(LaneLoops { step, lane, element: None });
    };
    let [step, lane, element] = parts(schedule, id, &[lanes, run])?;
    Ok(LaneLoops { step, lane, element: Some(element) })
}

/// The loop of `axis` alone, as every axis has in the default nest.
pub(super) fn own_loop(
    schedule: &Schedule<Open>,
    axis: IterVarId,
) -> Result<LoopId, ScheduleError> {
    schedule
        .loops()
        .loop_of(axis)
        .ok_or_else(|| ScheduleError::NotInNest(schedule.compute().iter_vars()[axis].name.clone()))
}

/// The block rows a group spans at most, as Triton's grouped ordering
/// (`GROUP_SIZE_M`) and CUTLASS's threadblock swizzle order a product's
/// blocks: a group's blocks run a column at a time, so the blocks running
/// at once read a few rows of one operand and a few columns of the other,
/// which stay in L2, rather than every column for one row. Hand-picked,
/// as Triton's tutorial picks it, until the search tunes it.
const GROUP_ROWS: u64 = 8;

/// The `batch` loops and the block's row and column loops fused onto
/// `blockIdx.x`, which no grid limit binds, the rows in groups where the
/// grid outlasts one wave.
pub(super) fn bind_blocks(
    schedule: &mut Schedule<Open>,
    batch: &[LoopId],
    blocks: [LoopId; 2],
) -> Result<(), ScheduleError> {
    let mut grid = batch.to_vec();
    grid.extend(grouped(schedule, batch, blocks)?);
    if let Some(grid) = fused(schedule, &grid)? {
        bind(schedule, grid, ThreadAxis::BlockX)?;
    }
    Ok(())
}

/// The block loops `row_block` and `column_block`, adjacent in the nest,
/// in the order the grid walks them: the rows split into groups as tall
/// as the largest divisor of their count up to `GROUP_ROWS`, so no group
/// overhangs, and each group's rows inside its columns. The rows stay in
/// order where no count from 2 to `GROUP_ROWS` divides them, and where
/// the grid, with its `batch` loops, has no more blocks than
/// `RESIDENT_GRID`: about what the GPU holds at once, whose blocks read
/// their tiles together in any order.
fn grouped(
    schedule: &mut Schedule<Open>,
    batch: &[LoopId],
    [row_block, column_block]: [LoopId; 2],
) -> Result<Vec<LoopId>, ScheduleError> {
    let extent = |id: &LoopId| schedule.loops().loops()[*id].extent.get();
    let rows = extent(&row_block);
    let blocks: u64 = batch.iter().chain([&row_block, &column_block]).map(extent).product();
    let divisor = (2..=GROUP_ROWS).rev().find(|&group| rows.is_multiple_of(group));
    let Some(group) = divisor.filter(|_| blocks > RESIDENT_GRID) else {
        return Ok(vec![row_block, column_block]);
    };
    let [row_group, row_in_group] = parts(schedule, row_block, &[group])?;
    let order = vec![row_group, column_block, row_in_group];
    schedule.apply(Primitive::Reorder { order: order.clone() })?;
    Ok(order)
}

/// `step`, at which operands are staged, pipelined over `wanted` stages
/// where it wants them, or as many as fit shared memory if fewer, each
/// stage the tiles staged at `step` as their buffers store them, beside one
/// copy of those staged elsewhere.
pub(super) fn pipeline_step(
    schedule: &mut Schedule<Open>,
    (step, wanted): (LoopId, Option<StageCount>),
    target: &Target,
) -> Result<(), ScheduleError> {
    let Some(wanted) = wanted else { return Ok(()) };
    let stage = schedule.staged_bytes_at(step)?;
    let held = ByteSize::new(schedule.staged_bytes()?.get().saturating_sub(stage.get()));
    if let Some(stages) = stages_for((stage, held), wanted, target) {
        schedule.apply(Primitive::Pipeline { loop_: step, stages })?;
    }
    Ok(())
}

/// Both `operands` staged in shared memory at `step`.
pub(super) fn stage_operands(
    schedule: &mut Schedule<Open>,
    operands: [TensorParamId; 2],
    step: LoopId,
) -> Result<(), ScheduleError> {
    for tensor in operands {
        schedule.apply(Primitive::CacheRead { tensor, at: step })?;
    }
    Ok(())
}

/// Each of `tensors`' staged tiles swizzled as CUTLASS's layouts are, so the
/// rows an `ldmatrix` reads fall in different banks: each whose rows have
/// a swizzle and that holds whole blocks of it.
pub(super) fn swizzle_tiles(
    schedule: &mut Schedule<Open>,
    tensors: &[TensorParamId],
) -> Result<(), ScheduleError> {
    for &tensor in tensors {
        let Some(extents) = schedule.staged_extents(tensor)? else { continue };
        let Some(held) = schedule.staged_dtype(tensor) else { continue };
        if let Some(swizzle) = Swizzle::for_tile(&extents, held.element_size().get()) {
            schedule.apply(Primitive::Swizzle { tensor, swizzle })?;
        }
    }
    Ok(())
}
