//! A softmax sum of few rows, as one query's attention over a cache is: a
//! block per row whose warps share the keys, each keeping a partial sum
//! (D162), a warp's lanes reading a key's depth and a value's elements side
//! by side, each its share of them in as few loads as they take (D187).

use super::attention_shape::{AttentionShape, OperandRead, attention_shape};
use super::matmul_loops::{LaneLoops, lane_loops, own_loop, parts};
use super::matmul_shape::loads;
use super::softmax::{SoftmaxAxes, softmax_axes};
use super::{bind, fused};
use crate::rule::{RuleError, ScheduleRule, values};
use crate::space::{Knob, Point, SearchSpace};
use ptxc_loop::{
    ComputeDef, IterVarId, LoopId, Open, Primitive, Schedule, ScheduleError, TensorParamId,
    ThreadAxis, WARP_LANES,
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

/// The lanes of a warp, which share the depth and the elements.
const LANES: u64 = WARP_LANES as u64;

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
    let whole = [*depth, *elements].into_iter().all(|axis| extent(axis) >= LANES);
    let some = extent(key) > 0;
    (whole && some).then_some(Shared { rows, key, depth: *depth, elements: *elements })
}

/// The operands a lane holds its share of in registers.
struct Held {
    queries: TensorParamId,
    keys: TensorParamId,
    values: TensorParamId,
    /// A lane's elements of a query and of a key.
    depth_share: u64,
    /// A lane's elements of a value.
    element_share: u64,
}

/// What a lane holds of `compute`'s operands, if it is attention whose
/// lanes' shares are whole, whose query is one for every key, and whose
/// operands are each loaded once, a lane's share of them adjacent.
fn held(compute: &ComputeDef, found: &Shared) -> Option<Held> {
    let AttentionShape { queries, keys, values, .. } = attention_shape(compute)?;
    let output = &compute.outputs().first()?.expr;
    let can_hold = |operand: &OperandRead, axis: IterVarId| {
        loads(output, operand.tensor) == 1 && operand.is_adjacent_along(compute, axis)
    };
    let can_hold_all = !queries.axes.contains(&found.key)
        && can_hold(&queries, found.depth)
        && can_hold(&keys, found.depth)
        && can_hold(&values, found.elements);
    can_hold_all.then_some(Held {
        depth_share: lane_share(compute, found.depth)?,
        element_share: lane_share(compute, found.elements)?,
        queries: queries.tensor,
        keys: keys.tensor,
        values: values.tensor,
    })
}

/// The points of `axis` each of a warp's lanes takes, if they divide it.
fn lane_share(compute: &ComputeDef, axis: IterVarId) -> Option<u64> {
    let extent = compute.iter_vars()[axis].extent.get();
    extent.is_multiple_of(LANES).then_some(extent / LANES)
}

/// The nest's loops inside the rows.
struct KeyLoops {
    /// One iteration over all the keys.
    once: LoopId,
    /// Each warp's steps.
    step: LoopId,
    /// The keys of a step.
    tile: LoopId,
    warp: LoopId,
    depth: LaneLoops,
    elements: LaneLoops,
}

impl KeyLoops {
    /// Every loop, outermost first.
    fn order(&self) -> Vec<LoopId> {
        let mut order = vec![self.once, self.step, self.tile, self.warp];
        for lanes in [&self.depth, &self.elements] {
            order.extend([lanes.step, lanes.lane]);
            order.extend(lanes.element);
        }
        order
    }
}

/// The nest: a block per row, steps of `key_tile` keys for each of `warps`
/// warps on `threadIdx.y`, then the depth and the elements, whose 32 lanes
/// take turns on `threadIdx.x`, each lane holding its share of the query, of
/// a key and of a value where it can.
fn warps_over_keys(
    schedule: &mut Schedule<Open>,
    found: &Shared,
    point: [u64; 2],
) -> Result<(), ScheduleError> {
    let held = held(schedule.compute(), found);
    let rows: Vec<LoopId> =
        found.rows.iter().map(|&axis| own_loop(schedule, axis)).collect::<Result<_, _>>()?;
    let nest = split_nest(schedule, (found, held.as_ref()), point)?;
    schedule.apply(Primitive::Reorder { order: [&rows[..], &nest.order()].concat() })?;
    if let Some(rows) = fused(schedule, &rows)? {
        bind(schedule, rows, ThreadAxis::BlockX)?;
    }
    bind(schedule, nest.warp, ThreadAxis::ThreadY)?;
    let mut unrolled = vec![nest.tile];
    for lanes in [&nest.depth, &nest.elements] {
        bind(schedule, lanes.lane, ThreadAxis::ThreadX)?;
        unrolled.push(lanes.step);
        unrolled.extend(lanes.element);
    }
    for loop_ in unrolled {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    held.map_or(Ok(()), |held| hold(schedule, &nest, &held))
}

/// The key, depth and element axes `found` split for `warps` warps that take
/// `key_tile` keys at a step, and lanes that take the shares `held` does in
/// one, or without it an element at each.
fn split_nest(
    schedule: &mut Schedule<Open>,
    (found, held): (&Shared, Option<&Held>),
    [warps, key_tile]: [u64; 2],
) -> Result<KeyLoops, ScheduleError> {
    let [key, depth, elements] =
        [found.key, found.depth, found.elements].map(|axis| own_loop(schedule, axis));
    let keys = schedule.compute().iter_vars()[found.key].extent.get();
    let steps = keys.div_ceil(warps).div_ceil(key_tile);
    let [once, step, tile, warp] = parts(schedule, key?, &[steps, key_tile, warps])?;
    let depth = lane_loops(schedule, depth?, held.map(|held| held.depth_share))?;
    let elements = lane_loops(schedule, elements?, held.map(|held| held.element_share))?;
    Ok(KeyLoops { once, step, tile, warp, depth, elements })
}

/// The operands of `held` in registers: the query for every key, and a key
/// and a value while it is read.
fn hold(schedule: &mut Schedule<Open>, nest: &KeyLoops, held: &Held) -> Result<(), ScheduleError> {
    for (tensor, at) in
        [(held.queries, nest.once), (held.keys, nest.depth.step), (held.values, nest.elements.step)]
    {
        schedule.apply(Primitive::CacheLocal { tensor, at })?;
    }
    Ok(())
}
