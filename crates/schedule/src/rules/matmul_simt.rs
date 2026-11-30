//! Matrix multiplication on CUDA cores, tiled as CUTLASS's SIMT GEMM is:
//! each block computes a tile of the output and each thread a smaller tile
//! of it in registers, and every step of the reduction stages the block's
//! slices of both operands in shared memory.

use super::bind;
use super::matmul_loops::{GemmLoops, bind_blocks, parts, pipeline_step, stage_operands};
use super::matmul_shape::{Product, operand_axes};
use crate::tiling::{BlockTile, TileShape};
use ptxc_core::Rank;
use ptxc_loop::{IterVarId, Open, Primitive, Schedule, ScheduleError, StageCount, ThreadAxis};
use ptxc_target::Target;

/// Hand-picked until the search tunes it: 256 threads, each accumulating a
/// 4 by 4 tile, over a 64 by 64 block tile staged 8 deep, so an f32 step
/// stages 4 KiB, pipelined over four stages.
const TILE: BlockTile = BlockTile {
    threads: TileShape { rows: 16, columns: 16 },
    per_thread: TileShape { rows: 4, columns: 4 },
    depth: 8,
    stages: StageCount::new(4),
};

/// Tiles a matrix product's `loops`: the batch loops and the block rows
/// and columns fused onto `blockIdx.x`, which no grid limit binds; the
/// block's threads on `threadIdx.y` and `threadIdx.x`, a thread's columns
/// innermost; and the reduction split into staged, pipelined steps, inside
/// which a thread sums its tile with the step's depth and its own rows and
/// columns unrolled. A `product`'s right operand stored depth innermost is
/// staged depth by columns.
pub(crate) fn tiled_on_cuda_cores(
    schedule: &mut Schedule<Open>,
    (loops, product): (&GemmLoops, Option<Product>),
    target: &Target,
) -> Result<(), ScheduleError> {
    if let Some(product) = product {
        stage_rhs_by_depth(schedule, product)?;
    }
    let [row_block, row_thread, row_own] =
        parts(schedule, loops.row, &[TILE.threads.rows, TILE.per_thread.rows])?;
    let [column_block, column_thread, column_own] =
        parts(schedule, loops.column, &[TILE.threads.columns, TILE.per_thread.columns])?;
    let [step, step_depth] = parts(schedule, loops.depth, &[TILE.depth])?;
    let mut order = loops.batch.clone();
    order.extend([row_block, column_block, row_thread, column_thread]);
    order.extend([step, step_depth, row_own, column_own]);
    schedule.apply(Primitive::Reorder { order })?;
    bind_blocks(schedule, &loops.batch, [row_block, column_block])?;
    bind(schedule, row_thread, ThreadAxis::ThreadY)?;
    bind(schedule, column_thread, ThreadAxis::ThreadX)?;
    stage_operands(schedule, loops.operands, step)?;
    pipeline_step(schedule, loops.operands, (step, TILE.step()), target)?;
    for loop_ in [step_depth, row_own, column_own] {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    Ok(())
}

/// Stages `product`'s right operand, where its layout stores its depth
/// innermost (`b` transposed), as rows of depth by columns, the order the
/// rule's threads read it in: a warp's reads at one step of the depth then
/// fall in different banks rather than one, 32 words apart. Its fill reads
/// the operand along the depth and writes the tile's columns, as CUTLASS's
/// SIMT tile iterators transpose a column-major operand (#189).
fn stage_rhs_by_depth(
    schedule: &mut Schedule<Open>,
    product: Product,
) -> Result<(), ScheduleError> {
    let compute = schedule.compute();
    let Some(axes) = operand_axes(compute, product.rhs) else { return Ok(()) };
    let order = compute.inputs()[product.rhs].layout.memory_order(Rank::new(axes.len()));
    if order.last().map(|axis| axes[axis.index()]) != Some(product.depth) {
        return Ok(());
    }
    let mut groups: Vec<Vec<IterVarId>> = axes
        .iter()
        .filter(|&&axis| axis != product.depth && axis != product.column)
        .map(|&axis| vec![axis])
        .collect();
    groups.extend([vec![product.depth], vec![product.column]]);
    schedule.apply(Primitive::Reindex { tensor: product.rhs, groups })
}
