//! Matrix multiplication on tensor cores, tiled as CUTLASS's tensor-op
//! GEMM is: each block computes a tile of the output, each warp a grid of
//! `mma` tiles of it held in fragments, and every step of the reduction
//! stages the block's slices of both operands in shared memory, from which
//! the warps load their fragments (D58).

use super::bind;
use super::matmul_loops::{
    GemmLoops, bind_blocks, parts, pipeline_step, stage_operands, swizzle_tiles,
};
use crate::tiling::{TensorCoreTile, TileShape};
use ptxc_loop::{
    ComputeDef, Open, Primitive, Schedule, ScheduleError, StageCount, TensorExpr, TensorParamId,
    ThreadAxis,
};
use ptxc_target::{MmaInstruction, Target};

/// Hand-picked until the search tunes them: four warps holding 2 by 4
/// `mma` tiles each, over a block tile of 64 by 64, staged two `mma` steps
/// deep, its steps pipelined over four stages and its tiles swizzled. With
/// the output staged (D151) it is no slower than the 128 by 128 tile on
/// any target model, and faster wherever an output's rows are no multiple
/// of 64 (D152).
pub(crate) const TILE: TensorCoreTile = TensorCoreTile {
    warps: TileShape { rows: 2, columns: 2 },
    per_warp: TileShape { rows: 2, columns: 4 },
    steps: 2,
    stages: StageCount::new(4),
};

/// The `mma` of `target` that computes the product of `operands` that
/// `compute` sums: one whose multiplicands are the type both operands are
/// read in, each its own or the float type its 8-bit integers are widened
/// to (D171), and whose accumulator is the type the products are summed in.
pub(crate) fn instruction(
    compute: &ComputeDef,
    [lhs, rhs]: [TensorParamId; 2],
    target: &Target,
) -> Option<MmaInstruction> {
    let [output] = compute.outputs() else { return None };
    let Some(TensorExpr::Reduce { body, .. }) = output.expr.reduction() else { return None };
    let read_in = |operand: TensorParamId| {
        let stored = compute.inputs()[operand].dtype;
        compute.widened_dtype(operand).unwrap_or(stored)
    };
    let multiplicands = read_in(lhs);
    let accumulator = compute.dtype_of(body);
    let same_operands = read_in(rhs) == multiplicands;
    let matches = |mma: &&MmaInstruction| {
        mma.multiplicands == multiplicands && mma.accumulator == accumulator
    };
    target.mma().iter().find(matches).copied().filter(|_| same_operands)
}

/// Tiles a matrix product's `loops` for `instruction` of `target`: the
/// batch loops and the block rows and columns fused onto `blockIdx.x`; the
/// block's warps on `threadIdx.y` and `threadIdx.z`, their lanes on
/// `threadIdx.x`; and the reduction split into staged, pipelined steps,
/// inside which each warp multiplies its tiles with the steps and tiles
/// unrolled and the innermost `mma` tile tensorized. The block's share is
/// `tile`.
pub(crate) fn tiled_on_tensor_cores(
    schedule: &mut Schedule<Open>,
    (loops, tile): (&GemmLoops, TensorCoreTile),
    (instruction, target): (MmaInstruction, &Target),
) -> Result<(), ScheduleError> {
    let shape = instruction.shape;
    let row_factors = [tile.warps.rows, tile.per_warp.rows, shape.m.get()];
    let [row_block, row_warp, row_tile, m] = parts(schedule, loops.row, &row_factors)?;
    let column_factors = [tile.warps.columns, tile.per_warp.columns, shape.n.get()];
    let [column_block, column_warp, column_tile, n] =
        parts(schedule, loops.column, &column_factors)?;
    let [step, step_depth, k] = parts(schedule, loops.depth, &[tile.steps, shape.k.get()])?;
    let mut order = loops.batch.clone();
    order.extend([row_block, column_block, row_warp, column_warp]);
    order.extend([step, step_depth, row_tile, column_tile, m, n, k]);
    schedule.apply(Primitive::Reorder { order })?;
    bind_blocks(schedule, &loops.batch, [row_block, column_block])?;
    bind(schedule, row_warp, ThreadAxis::ThreadY)?;
    bind(schedule, column_warp, ThreadAxis::ThreadZ)?;
    stage_operands(schedule, loops.operands, step)?;
    widen_tiles(schedule, loops.operands, instruction)?;
    swizzle_tiles(schedule, &loops.operands)?;
    pipeline_step(schedule, (step, tile.stages), target)?;
    for loop_ in [step_depth, row_tile, column_tile] {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    schedule.apply(Primitive::Tensorize { m, n, k, instruction })?;
    stage_output_where_it_fits(schedule, target)
}

/// Each of `operands`' staged tiles held in `instruction`'s multiplicand
/// type, where the operand is stored in a narrower one.
fn widen_tiles(
    schedule: &mut Schedule<Open>,
    operands: [TensorParamId; 2],
    instruction: MmaInstruction,
) -> Result<(), ScheduleError> {
    for tensor in operands {
        if schedule.compute().inputs()[tensor].dtype != instruction.multiplicands {
            schedule.apply(Primitive::Widen { tensor })?;
        }
    }
    Ok(())
}

/// The output written through shared memory in runs of adjacent elements
/// (D151) where the tile and shared memory allow it, as CUTLASS's epilogue
/// writes every tile it can.
fn stage_output_where_it_fits(
    schedule: &mut Schedule<Open>,
    target: &Target,
) -> Result<(), ScheduleError> {
    let mut staged = schedule.clone();
    staged.apply(Primitive::StageOutput)?;
    if staged.clone().validate(target).is_ok() {
        *schedule = staged;
    }
    Ok(())
}
