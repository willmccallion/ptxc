//! A product of few rows whose right operand is stored depth innermost, as
//! a GEMV over that operand's rows: a warp per column, its lanes along the
//! depth reading the column's elements side by side, each lane keeping a
//! partial for every row, which shuffles then combine (D106, D107), as
//! BLAS libraries' `gemv` kernels and TVM's schedules for one row do.

use super::fused;
use super::matmul_loops::{GemmLoops, parts, product_loops};
use super::matmul_shape::{Product, operand_axes, product};
use crate::rule::{RuleError, ScheduleRule, values};
use crate::space::{Knob, Point, SearchSpace};
use ptxc_core::Rank;
use ptxc_loop::{ComputeDef, Open, Primitive, Schedule, ScheduleError, ThreadAxis, WARP_LANES};
use ptxc_target::Target;
use std::sync::Arc;

/// The columns a block takes, a warp each.
const WARPS: Knob = Knob { name: "warps", values: &[1, 2, 4, 8] };

/// The most rows a lane keeps a partial for, in registers.
pub(crate) const MOST_ROWS: u64 = 16;

/// The most rows the rule takes by default: up to 4, it matched or beat
/// the vendor BLAS on every f32 NT problem of the sweep, where the CUDA-core tile
/// for few rows ran 2 to 3 times slower; at 16 the tile was faster (D107).
const DEFAULT_ROWS: u64 = 4;

/// Columns a block takes by default: 4 warps, 128 threads, which the sweep
/// found as fast as 2 or 8.
const DEFAULT_WARPS: u64 = 4;

/// A warp per column of a product of few rows (D107).
pub(crate) struct WarpGemv;

impl ScheduleRule for WarpGemv {
    fn name(&self) -> &'static str {
        "warp_gemv"
    }

    fn applies(&self, compute: &ComputeDef, _target: &Target) -> bool {
        gemv(compute).is_some()
    }

    fn space(&self) -> SearchSpace {
        SearchSpace::new(vec![WARPS])
    }

    fn default_point(&self, _compute: &Arc<ComputeDef>, _target: &Target) -> Point {
        Point::new(vec![DEFAULT_WARPS])
    }

    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        _target: &Target,
    ) -> Result<(), RuleError> {
        let [warps] = values(self.name(), &self.space(), point)?;
        let Some(found) = gemv(schedule.compute()) else {
            return Err(RuleError::NotApplicable { rule: self.name() });
        };
        let loops = product_loops(schedule, found)?;
        Ok(warp_per_column(schedule, &loops, warps)?)
    }
}

/// Whether `compute` takes this rule by default: it applies, to no more
/// than `DEFAULT_ROWS` rows.
pub(crate) fn is_default(compute: &ComputeDef) -> bool {
    gemv(compute).is_some_and(|found| compute.iter_vars()[found.row].extent.get() <= DEFAULT_ROWS)
}

/// `compute` as a product this rule takes: its right operand stored depth
/// innermost, so a warp's lanes read a column's depth side by side; no
/// more than `MOST_ROWS` rows; and at least a warp's depth.
pub(crate) fn gemv(compute: &ComputeDef) -> Option<Product> {
    let found = product(compute)?;
    let axes = operand_axes(compute, found.rhs)?;
    let order = compute.inputs()[found.rhs].layout.memory_order(Rank::new(axes.len()));
    let depth_innermost = order.last().map(|axis| axes[axis.index()]) == Some(found.depth);
    let extent = |axis: ptxc_loop::IterVarId| compute.iter_vars()[axis].extent.get();
    let fits = extent(found.row) <= MOST_ROWS && extent(found.depth) >= u64::from(WARP_LANES);
    (depth_innermost && fits).then_some(found)
}

/// `loops` as warps over columns: the batch loops and blocks of `warps`
/// columns over `blockIdx.x`, a column's warp on `threadIdx.y`, its lanes
/// over the depth on `threadIdx.x`, and the rows unrolled inside the
/// depth's serial steps, a partial for each in every lane.
fn warp_per_column(
    schedule: &mut Schedule<Open>,
    loops: &GemmLoops,
    warps: u64,
) -> Result<(), ScheduleError> {
    let [column_block, column_warp] = parts(schedule, loops.column, &[warps])?;
    let [step, lane] = parts(schedule, loops.depth, &[u64::from(WARP_LANES)])?;
    let mut order = loops.batch.clone();
    order.extend([column_block, column_warp, step, lane, loops.row]);
    schedule.apply(Primitive::Reorder { order })?;
    let outer: Vec<_> = loops.batch.iter().copied().chain([column_block]).collect();
    if let Some(blocks) = fused(schedule, &outer)? {
        schedule.apply(Primitive::Bind { loop_: blocks, axis: ThreadAxis::BlockX })?;
    }
    schedule.apply(Primitive::Bind { loop_: column_warp, axis: ThreadAxis::ThreadY })?;
    schedule.apply(Primitive::Bind { loop_: lane, axis: ThreadAxis::ThreadX })?;
    schedule.apply(Primitive::Unroll { loop_: loops.row })?;
    Ok(())
}
