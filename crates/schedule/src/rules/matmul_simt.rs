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

/// Until the search tunes it: 256 threads, each accumulating a 4 by 4 tile,
/// over a 64 by 64 block tile staged 32 deep, the deepest of 8, 16 and 32
/// timed and the fastest (D98), so an f32 step stages 16 KiB, pipelined over
/// three stages, or two where a padded tile leaves room for no third.
const TILE: BlockTile = BlockTile {
    threads: TileShape { rows: 16, columns: 16 },
    per_thread: TileShape { rows: 4, columns: 4 },
    depth: 32,
    stages: StageCount::new(3),
};

/// The most output rows the tile for few rows takes.
const FEW_ROWS: u64 = 16;

/// The most rows of its output one thread of the tile for few rows sums.
const FEW_ROWS_PER_THREAD: u64 = 4;

/// The tile for an output of `rows` rows: `TILE`, or for no more than
/// `FEW_ROWS`, a tile as few rows tall as covers them, a thread summing up
/// to 4, and 128 columns wide, 32 threads of 4 each, so no thread sums
/// rows past the output's and the columns spread over more blocks (#180).
pub(crate) fn default_tile(rows: u64) -> BlockTile {
    if rows > FEW_ROWS {
        return TILE;
    }
    let per_thread = rows.next_power_of_two().min(FEW_ROWS_PER_THREAD);
    BlockTile {
        threads: TileShape { rows: rows.div_ceil(per_thread).next_power_of_two(), columns: 32 },
        per_thread: TileShape { rows: per_thread, columns: 4 },
        ..TILE
    }
}

/// The elements of the depth a thread's fragments hold: as many as one
/// 16-byte load of f32 reads along a row of the depth.
pub(crate) const FRAGMENT_DEPTH: u64 = 4;

/// The bytes after each row of a tile filled down its columns: one unit
/// of a 16-byte load.
const PADDING_BYTES: u64 = 16;

/// Tiles a matrix product's `loops`: the batch loops and the block rows
/// and columns fused onto `blockIdx.x`, which no grid limit binds; the
/// block's threads on `threadIdx.y` and `threadIdx.x`, a thread's columns
/// innermost; and the reduction split into staged, pipelined steps, inside
/// which a thread sums its tile with the step's depth and its own rows and
/// columns unrolled. Every `FRAGMENT_DEPTH` elements of the depth a thread
/// first copies its rows and columns of both operands over them into
/// registers, as CUTLASS's SIMT warp iterators load a thread's fragments,
/// with 16-byte loads along whichever of the two the tile holds adjacent
/// (D97). The right operand `transposed`, if any, is staged depth by
/// columns transposed from how it is stored, its tile's rows padded. The
/// block's share is `tile`, whose depth is a multiple of `FRAGMENT_DEPTH`.
pub(crate) fn tiled_on_cuda_cores(
    schedule: &mut Schedule<Open>,
    (loops, transposed): (&GemmLoops, Option<TensorParamId>),
    (tile, target): (BlockTile, &Target),
) -> Result<(), ScheduleError> {
    let [row_block, row_thread, row_own] =
        parts(schedule, loops.row, &[tile.threads.rows, tile.per_thread.rows])?;
    let [column_block, column_thread, column_own] =
        parts(schedule, loops.column, &[tile.threads.columns, tile.per_thread.columns])?;
    let [step, fragment, fragment_depth] =
        parts(schedule, loops.depth, &[tile.depth / FRAGMENT_DEPTH, FRAGMENT_DEPTH])?;
    let mut order = loops.batch.clone();
    order.extend([row_block, column_block, row_thread, column_thread]);
    order.extend([step, fragment, fragment_depth, row_own, column_own]);
    schedule.apply(Primitive::Reorder { order })?;
    bind_blocks(schedule, &loops.batch, [row_block, column_block])?;
    bind(schedule, row_thread, ThreadAxis::ThreadY)?;
    bind(schedule, column_thread, ThreadAxis::ThreadX)?;
    stage_operands(schedule, loops.operands, step)?;
    widen_scaled(schedule, loops.operands)?;
    if let Some(tensor) = transposed {
        pad_rows_by_depth(schedule, tensor)?;
    }
    pipeline_step(schedule, (step, tile.stages), target)?;
    for tensor in loops.operands {
        schedule.apply(Primitive::CacheLocal { tensor, at: fragment })?;
    }
    for loop_ in [fragment, fragment_depth, row_own, column_own] {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    Ok(())
}

/// Each of `operands`' staged tiles made to hold its elements scaled, where
/// each is read with another input's, such as its block's scale: the fill
/// then loads that once for each element, or run of them, and not every
/// thread that multiplies it (D177). A tile of elements only cast stays as
/// small as they are.
fn widen_scaled(
    schedule: &mut Schedule<Open>,
    operands: [TensorParamId; 2],
) -> Result<(), ScheduleError> {
    for tensor in operands {
        let widened = schedule.compute().widened_read(tensor);
        if widened.is_some_and(|read| read.loads().len() > 1) {
            schedule.apply(Primitive::Widen { tensor })?;
        }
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
pub(crate) fn stage_rhs_by_depth(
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

/// Pads the rows of `tensor`'s tile, staged depth by columns, by one 16-byte
/// unit, as CUTLASS's SIMT mainloops pad a tile they transpose into
/// (`simt_transpose_padding`): each row then starts 4 banks after the one
/// before and stays aligned for its fragments' 16-byte loads. The fill
/// writes a column 8 rows at a time, which fall in 8 groups of 4 banks, so
/// a warp's writes to 4 columns fall in 32 banks (D93, D98).
fn pad_rows_by_depth(
    schedule: &mut Schedule<Open>,
    tensor: TensorParamId,
) -> Result<(), ScheduleError> {
    let Some(held) = schedule.staged_dtype(tensor) else { return Ok(()) };
    let Some(padding) = RowPadding::new(PADDING_BYTES / held.element_size().get()) else {
        return Ok(());
    };
    schedule.apply(Primitive::PadRows { tensor, padding })
}
