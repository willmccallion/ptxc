//! The tiled rules as sketches: a matrix product or convolution on CUDA
//! cores, or on tensor cores where the target has an `mma` for its types,
//! the block's tile left open as knobs.

use super::conv_implicit_gemm::{RightTile, gemm_loops, implicit_gemm};
use super::matmul_loops::{GemmLoops, product_loops};
use super::matmul_shape::{Product, product};
use super::{matmul_mma, matmul_simt};
use crate::rule::{RuleError, ScheduleRule, values};
use crate::space::{Knob, Point, SearchSpace};
use crate::tiling::{BlockTile, TensorCoreTile, TileShape};
use ptxc_loop::{ComputeDef, Open, Schedule, ScheduleError, StageCount, TensorParamId};
use ptxc_target::{MmaInstruction, Target};
use std::sync::Arc;

const THREAD_ROWS: Knob = Knob { name: "thread_rows", values: &[1, 2, 4, 8, 16, 32] };
const THREAD_COLUMNS: Knob = Knob { name: "thread_columns", values: &[1, 2, 4, 8, 16, 32] };
const ROWS_PER_THREAD: Knob = Knob { name: "rows_per_thread", values: &[1, 2, 4, 8] };
const COLUMNS_PER_THREAD: Knob = Knob { name: "columns_per_thread", values: &[1, 2, 4, 8] };
/// Multiples of a thread's fragment depth.
const DEPTH: Knob = Knob { name: "depth", values: &[8, 16, 32, 64] };
const WARP_ROWS: Knob = Knob { name: "warp_rows", values: &[1, 2, 4] };
const WARP_COLUMNS: Knob = Knob { name: "warp_columns", values: &[1, 2, 4] };
const TILE_ROWS: Knob = Knob { name: "tile_rows", values: &[1, 2, 4, 8] };
const TILE_COLUMNS: Knob = Knob { name: "tile_columns", values: &[1, 2, 4, 8] };
const STEPS: Knob = Knob { name: "steps", values: &[1, 2, 4] };
/// The stages a pipeline wants; it takes as many as fit (D98).
const STAGES: Knob = Knob { name: "stages", values: &[2, 3, 4] };

/// `schedule`'s nest, a default one, as a matrix product's loops: a
/// product's own, or a convolution's after reindexing its operands as
/// matrices and fusing its groups (D70); and the product, where it is one.
/// None where `schedule` computes neither.
fn gemm(
    schedule: &mut Schedule<Open>,
) -> Result<Option<(GemmLoops, Option<Product>)>, ScheduleError> {
    if let Some(found) = product(schedule.compute()) {
        return Ok(Some((product_loops(schedule, found)?, Some(found))));
    }
    match implicit_gemm(schedule.compute()) {
        Some(convolution) => {
            let (loops, _) = gemm_loops(schedule, &convolution, RightTile::AsStored)?;
            Ok(Some((loops, None)))
        }
        None => Ok(None),
    }
}

/// `schedule`'s nest as `gemm` gives it, for CUDA cores: the right
/// operand's tile rows of depth by columns, transposed from how it is
/// stored where it stores its depth innermost (D97, #328); and that
/// operand, if it is transposed. None where `schedule` computes neither a
/// product nor a convolution.
fn cuda_core_gemm(
    schedule: &mut Schedule<Open>,
) -> Result<Option<(GemmLoops, Option<TensorParamId>)>, ScheduleError> {
    if let Some(found) = product(schedule.compute()) {
        let loops = product_loops(schedule, found)?;
        return Ok(Some((loops, matmul_simt::stage_rhs_by_depth(schedule, found)?)));
    }
    match implicit_gemm(schedule.compute()) {
        Some(convolution) => {
            Ok(Some(gemm_loops(schedule, &convolution, RightTile::DepthByColumns)?))
        }
        None => Ok(None),
    }
}

/// The operands of `compute` as a matrix product or a convolution as one.
fn operands(compute: &ComputeDef) -> Option<[TensorParamId; 2]> {
    if let Some(found) = product(compute) {
        return Some([found.lhs, found.rhs]);
    }
    implicit_gemm(compute).map(|convolution| [convolution.lhs.0, convolution.rhs.0])
}

/// The `mma` of `target` that multiplies `compute`'s operands, if it is a
/// product or a convolution and the target has one.
fn instruction(compute: &ComputeDef, target: &Target) -> Option<MmaInstruction> {
    matmul_mma::instruction(compute, operands(compute)?, target)
}

/// A product or convolution on CUDA cores (D56), its block tile the knobs.
pub(crate) struct CudaCoreProduct;

/// A product or convolution on tensor cores (D58), its block tile the
/// knobs.
pub(crate) struct TensorCoreProduct;

/// `stages` as a stage count; the knob's values are all counts.
fn stage_count(stages: u64) -> Option<StageCount> {
    u32::try_from(stages).ok().and_then(StageCount::new)
}

impl ScheduleRule for CudaCoreProduct {
    fn name(&self) -> &'static str {
        "cuda_cores"
    }

    fn applies(&self, compute: &ComputeDef, _target: &Target) -> bool {
        operands(compute).is_some()
    }

    fn space(&self) -> SearchSpace {
        let knobs = [THREAD_ROWS, THREAD_COLUMNS, ROWS_PER_THREAD, COLUMNS_PER_THREAD, DEPTH];
        SearchSpace::new([&knobs[..], &[STAGES]].concat())
    }

    fn default_point(&self, compute: &Arc<ComputeDef>, _target: &Target) -> Point {
        let mut schedule = Schedule::new(Arc::clone(compute));
        let rows = match gemm(&mut schedule) {
            Ok(Some((loops, _))) => schedule.loops().loops()[loops.row].extent.get(),
            _ => u64::MAX,
        };
        let tile = matmul_simt::default_tile(rows);
        let stages = tile.stages.map_or(2, |stages| u64::from(stages.get()));
        Point::new(vec![
            tile.threads.rows,
            tile.threads.columns,
            tile.per_thread.rows,
            tile.per_thread.columns,
            tile.depth,
            stages,
        ])
    }

    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        target: &Target,
    ) -> Result<(), RuleError> {
        let [thread_rows, thread_columns, rows, columns, depth, stages] =
            values(self.name(), &self.space(), point)?;
        let tile = BlockTile {
            threads: TileShape { rows: thread_rows, columns: thread_columns },
            per_thread: TileShape { rows, columns },
            depth,
            stages: stage_count(stages),
        };
        let Some(nest) = cuda_core_gemm(schedule)? else {
            return Err(RuleError::NotApplicable { rule: self.name() });
        };
        Ok(matmul_simt::tiled_on_cuda_cores(schedule, (&nest.0, nest.1), (tile, target))?)
    }
}

impl ScheduleRule for TensorCoreProduct {
    fn name(&self) -> &'static str {
        "tensor_cores"
    }

    fn applies(&self, compute: &ComputeDef, target: &Target) -> bool {
        instruction(compute, target).is_some()
    }

    fn space(&self) -> SearchSpace {
        SearchSpace::new(vec![WARP_ROWS, WARP_COLUMNS, TILE_ROWS, TILE_COLUMNS, STEPS, STAGES])
    }

    fn default_point(&self, compute: &Arc<ComputeDef>, target: &Target) -> Point {
        let mut schedule = Schedule::new(Arc::clone(compute));
        let found = gemm(&mut schedule).ok().flatten();
        let shape = instruction(compute, target).map(|mma| mma.shape);
        let tile = match (found, shape) {
            (Some((loops, _)), Some(shape)) => matmul_mma::default_tile(&schedule, &loops, shape),
            _ => matmul_mma::LARGE,
        };
        let stages = tile.stages.map_or(2, |stages| u64::from(stages.get()));
        Point::new(vec![
            tile.warps.rows,
            tile.warps.columns,
            tile.per_warp.rows,
            tile.per_warp.columns,
            tile.steps,
            stages,
        ])
    }

    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        target: &Target,
    ) -> Result<(), RuleError> {
        let [warp_rows, warp_columns, rows, columns, steps, stages] =
            values(self.name(), &self.space(), point)?;
        let tile = TensorCoreTile {
            warps: TileShape { rows: warp_rows, columns: warp_columns },
            per_warp: TileShape { rows, columns },
            steps,
            stages: stage_count(stages),
        };
        let not_applied = || RuleError::NotApplicable { rule: self.name() };
        let mma = instruction(schedule.compute(), target).ok_or_else(not_applied)?;
        let Some((loops, _)) = gemm(schedule)? else { return Err(not_applied()) };
        Ok(matmul_mma::tiled_on_tensor_cores(schedule, (&loops, tile), (mma, target))?)
    }
}
