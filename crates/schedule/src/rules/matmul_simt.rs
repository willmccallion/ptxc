//! Matrix multiplication on CUDA cores, tiled as CUTLASS's SIMT GEMM is:
//! each block computes a tile of the output and each thread a smaller tile
//! of it in registers, and every step of the reduction stages the block's
//! slices of both operands in shared memory.

use super::bind;
use super::matmul_loops::{GemmLoops, bind_blocks, parts, pipeline_step, stage_operands};
use super::matmul_shape::{Product, operand_axes};
use crate::tiling::{BlockTile, TileShape};
use ptxc_core::Rank;
use ptxc_loop::{
    IterVarId, Open, Primitive, RowPadding, Schedule, ScheduleError, StageCount, TensorParamId,
    ThreadAxis,
};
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

/// The elements of the depth a thread's fragments hold: as many as one
/// 16-byte load of f32 reads along a row of the depth.
const FRAGMENT_DEPTH: u64 = 4;

/// The bytes of a word of a shared-memory bank.
const BANK_BYTES: u64 = 4;

/// Tiles a matrix product's `loops`: the batch loops and the block rows
/// and columns fused onto `blockIdx.x`, which no grid limit binds; the
/// block's threads on `threadIdx.y` and `threadIdx.x`, a thread's columns
/// innermost; and the reduction split into staged, pipelined steps, inside
/// which a thread sums its tile with the step's depth and its own rows and
/// columns unrolled. Every `FRAGMENT_DEPTH` elements of the depth a thread
/// first copies its rows and columns of both operands over them into
/// registers, as CUTLASS's SIMT warp iterators load a thread's fragments,
/// with 16-byte loads along whichever of the two the tile holds adjacent
/// (D97). A `product`'s right operand stored depth innermost is staged
/// depth by columns, its tile's rows padded.
pub(crate) fn tiled_on_cuda_cores(
    schedule: &mut Schedule<Open>,
    (loops, product): (&GemmLoops, Option<Product>),
    target: &Target,
) -> Result<(), ScheduleError> {
    let by_depth = match product {
        Some(product) => stage_rhs_by_depth(schedule, product)?,
        None => None,
    };
    let [row_block, row_thread, row_own] =
        parts(schedule, loops.row, &[TILE.threads.rows, TILE.per_thread.rows])?;
    let [column_block, column_thread, column_own] =
        parts(schedule, loops.column, &[TILE.threads.columns, TILE.per_thread.columns])?;
    let [step, fragment, fragment_depth] =
        parts(schedule, loops.depth, &[TILE.depth / FRAGMENT_DEPTH, FRAGMENT_DEPTH])?;
    let mut order = loops.batch.clone();
    order.extend([row_block, column_block, row_thread, column_thread]);
    order.extend([step, fragment, fragment_depth, row_own, column_own]);
    schedule.apply(Primitive::Reorder { order })?;
    bind_blocks(schedule, &loops.batch, [row_block, column_block])?;
    bind(schedule, row_thread, ThreadAxis::ThreadY)?;
    bind(schedule, column_thread, ThreadAxis::ThreadX)?;
    stage_operands(schedule, loops.operands, step)?;
    if let Some(tensor) = by_depth {
        pad_rows_by_depth(schedule, tensor, target)?;
    }
    pipeline_step(schedule, loops.operands, (step, TILE.step()), target)?;
    for tensor in loops.operands {
        schedule.apply(Primitive::CacheLocal { tensor, at: fragment })?;
    }
    for loop_ in [fragment, fragment_depth, row_own, column_own] {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    Ok(())
}

/// Stages `product`'s right operand, where its layout stores its depth
/// innermost (`b` transposed), as rows of depth by columns, the order the
/// rule's threads read it in: a warp's reads at one step of the depth then
/// fall in different banks rather than one, 32 words apart. Its fill reads
/// the operand along the depth and writes the tile's columns, as CUTLASS's
/// SIMT tile iterators transpose a column-major operand (#189). The
/// operand, if it is staged so.
fn stage_rhs_by_depth(
    schedule: &mut Schedule<Open>,
    product: Product,
) -> Result<Option<TensorParamId>, ScheduleError> {
    let compute = schedule.compute();
    let Some(axes) = operand_axes(compute, product.rhs) else { return Ok(None) };
    let order = compute.inputs()[product.rhs].layout.memory_order(Rank::new(axes.len()));
    if order.last().map(|axis| axes[axis.index()]) != Some(product.depth) {
        return Ok(None);
    }
    let mut groups: Vec<Vec<IterVarId>> = axes
        .iter()
        .filter(|&&axis| axis != product.depth && axis != product.column)
        .map(|&axis| vec![axis])
        .collect();
    groups.extend([vec![product.depth], vec![product.column]]);
    schedule.apply(Primitive::Reindex { tensor: product.rhs, groups })?;
    Ok(Some(product.rhs))
}

/// Pads the rows of `tensor`'s tile, staged depth by columns, by a warp's
/// lanes over the tile's depth in words, 4 for the 8-deep tile, as CUTLASS's
/// SIMT mainloops pad a tile they transpose into (`simt_transpose_padding`).
/// A warp's fill writes that many columns at once, each down the tile's
/// rows, and each row then starts that many banks after the one before, so
/// the warp's 32 writes fall in 32 banks, where rows a multiple of 32 words
/// long put each column's in one (D93).
fn pad_rows_by_depth(
    schedule: &mut Schedule<Open>,
    tensor: TensorParamId,
    target: &Target,
) -> Result<(), ScheduleError> {
    let warp = u64::from(target.limits().warp_size.get());
    let element = schedule.compute().inputs()[tensor].dtype.element_size().get();
    let elements = (warp / TILE.depth) * BANK_BYTES / element;
    let Some(padding) = RowPadding::new(elements) else { return Ok(()) };
    schedule.apply(Primitive::PadRows { tensor, padding })
}
