//! A softmax sum of few rows, as one query's attention over a cache is: a
//! block per row whose warps share the keys, each keeping a partial sum
//! (D162), a warp's lanes reading a key's depth and a value's elements side
//! by side.

use super::matmul_loops::{own_loop, parts};
use super::softmax::{SoftmaxAxes, softmax_axes};
use super::{bind, fused};
use crate::rule::{RuleError, ScheduleRule, values};
use crate::space::{Knob, Point, SearchSpace};
use ptxc_loop::{
    ComputeDef, IterVarId, LoopId, Open, Primitive, Schedule, ScheduleError, ThreadAxis, WARP_LANES,
};
use ptxc_target::Target;
use std::sync::Arc;

/// The warps sharing a row's keys.
const WARPS: Knob = Knob { name: "warps", values: &[4, 8, 16, 32] };

/// The keys each warp takes at a step, whose loads overlap and which rescale
/// its sums once.
const KEY_TILE: Knob = Knob { name: "key_tile", values: &[1, 2, 4, 8] };

/// The keys of a warp's step by default.
const DEFAULT_KEY_TILE: u64 = 2;

/// The warps the default spreads over the grid's rows, as a sweep on the RTX
/// 4060 Ti favoured: 32 a row up to 32 rows, down to 4 from 256 (D162).
const GRID_WARPS: u64 = 1024;

/// The most rows the rule takes by default: past them a thread a row fills
/// the GPU, and was as fast or faster at every length of the sweep (D162).
const DEFAULT_ROWS: u64 = 4096;

/// Warps sharing each row's keys.
pub(crate) struct KeyWarps;

/// The axes of a softmax sum this rule schedules.
struct Shared {
    rows: Vec<IterVarId>,
    key: IterVarId,
    depth: IterVarId,
    elements: IterVarId,
}

impl Shared {
    /// The rows of `compute`, whose axes these are.
    fn row_count(&self, compute: &ComputeDef) -> u64 {
        let extents = self.rows.iter().map(|&axis| compute.iter_vars()[axis].extent.get());
        extents.fold(1, u64::saturating_mul)
    }
}

impl ScheduleRule for KeyWarps {
    fn name(&self) -> &'static str {
        "key_warps"
    }

    fn applies(&self, compute: &ComputeDef, _target: &Target) -> bool {
        shared(compute).is_some()
    }

    fn space(&self) -> SearchSpace {
        SearchSpace::new(vec![WARPS, KEY_TILE])
    }

    /// The most warps a row that `GRID_WARPS` gives each, of the knob's.
    fn default_point(&self, compute: &Arc<ComputeDef>, _target: &Target) -> Point {
        let rows = shared(compute).map_or(1, |found| found.row_count(compute));
        let most = GRID_WARPS / rows.max(1);
        let fewest = WARPS.values[0];
        let warps = WARPS.values.iter().copied().filter(|&warps| warps <= most).max();
        Point::new(vec![warps.unwrap_or(fewest), DEFAULT_KEY_TILE])
    }

    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        _target: &Target,
    ) -> Result<(), RuleError> {
        let [warps, key_tile] = values(self.name(), &self.space(), point)?;
        let Some(found) = shared(schedule.compute()) else {
            return Err(RuleError::NotApplicable { rule: self.name() });
        };
        Ok(warps_over_keys(schedule, &found, [warps, key_tile])?)
    }
}

/// Whether `compute` takes this rule by default: it applies, to no more
/// than `DEFAULT_ROWS` rows.
pub(crate) fn is_default(compute: &ComputeDef) -> bool {
    shared(compute).is_some_and(|found| found.row_count(compute) <= DEFAULT_ROWS)
}

/// `compute`'s axes, if it is a softmax sum of one product over one axis
/// and of rows of elements along one, each at least a warp's lanes long.
fn shared(compute: &ComputeDef) -> Option<Shared> {
    let SoftmaxAxes { rows, key, product, elements } = softmax_axes(compute)?;
    let ([depth], [elements]) = (&product[..], &elements[..]) else { return None };
    let extent = |axis: IterVarId| compute.iter_vars()[axis].extent.get();
    let whole = [*depth, *elements].into_iter().all(|axis| extent(axis) >= u64::from(WARP_LANES));
    let some = extent(key) > 0;
    (whole && some).then_some(Shared { rows, key, depth: *depth, elements: *elements })
}

/// The nest: a block per row, steps of `key_tile` keys for each of `warps`
/// warps on `threadIdx.y`, then steps of the depth and of the elements whose 32
/// lanes take turns on `threadIdx.x`.
fn warps_over_keys(
    schedule: &mut Schedule<Open>,
    found: &Shared,
    [warps, key_tile]: [u64; 2],
) -> Result<(), ScheduleError> {
    let lanes = u64::from(WARP_LANES);
    let rows: Vec<LoopId> =
        found.rows.iter().map(|&axis| own_loop(schedule, axis)).collect::<Result<_, _>>()?;
    let [key, depth, elements] =
        [found.key, found.depth, found.elements].map(|axis| own_loop(schedule, axis));
    let [key_step, key_tile, warp] = parts(schedule, key?, &[key_tile, warps])?;
    let [depth_step, depth_lane] = parts(schedule, depth?, &[lanes])?;
    let [element_step, element_lane] = parts(schedule, elements?, &[lanes])?;
    let mut order = rows.clone();
    order.extend([key_step, key_tile, warp, depth_step, depth_lane, element_step, element_lane]);
    schedule.apply(Primitive::Reorder { order })?;
    if let Some(rows) = fused(schedule, &rows)? {
        bind(schedule, rows, ThreadAxis::BlockX)?;
    }
    bind(schedule, warp, ThreadAxis::ThreadY)?;
    bind(schedule, depth_lane, ThreadAxis::ThreadX)?;
    bind(schedule, element_lane, ThreadAxis::ThreadX)?;
    for loop_ in [key_tile, depth_step, element_step] {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    Ok(())
}
