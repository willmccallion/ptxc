//! Softmax sums on tensor cores, as FlashAttention-2's kernel schedules
//! attention (D115, D116): a block per tile of query rows of one batch and
//! head, a warp per 16 of them on `threadIdx.y`; Q staged in shared memory
//! once and held in each warp's registers (D145), then for each step of
//! keys, K and V staged, and for each 16 keys of it both products
//! tensorized with the scores in registers. The staged tiles are swizzled,
//! as FlashAttention-2's are.

use super::matmul_loops::{own_loop, parts, pipeline_step, swizzle_tiles};
use super::{bind, fused};
use crate::rule::{RuleError, ScheduleRule, values};
use crate::space::{Knob, Point, SearchSpace};
use ptxc_core::{ByteDType, ByteSize, DType};
use ptxc_loop::{
    BinaryOp, ComputeDef, IndexVar, IterVarId, LoopId, Open, Primitive, ReduceOp, Schedule,
    ScheduleError, StageCount, TensorExpr, TensorParamId, ThreadAxis,
};
use ptxc_target::{MmaInstruction, Target};
use std::sync::Arc;

/// The warps of a block, each 16 query rows.
const WARPS: Knob = Knob { name: "warps", values: &[1, 2, 4] };

/// The keys staged in shared memory each step, a multiple of the 16 an
/// `mma` takes.
const KEY_TILE: Knob = Knob { name: "key_tile", values: &[16, 32, 64] };

/// The rows of one warp's tile, and the keys and depth of one `mma` step:
/// `m16n8k16`'s.
const TILE: u64 = 16;

/// The output elements of one tile: `m16n8k16`'s `n`.
const ELEMENTS: u64 = 8;

/// The longest step of keys the default stages: for heads 64 wide, 32 keys
/// keep a block's tiles in 24 KiB, so four blocks of four warps share an
/// SM, where 64 keys fit two (D145); for heads 128 wide, 64 leave no room
/// for a second stage (D166).
const DEFAULT_KEY_STEP: u64 = 32;

/// The stages a key step's copies are pipelined over: 2 loads the next
/// step's tiles while this step's multiply, as shared memory allows.
const STAGES: Knob = Knob { name: "stages", values: &[1, 2] };

/// The stages the default pipelines over: faster on BERT-base at batch 8
/// by 2% and within 0.5% at batches 1 and 32 (D116).
const PIPELINED: u64 = 2;

/// Attention as one softmax sum on tensor cores.
pub(crate) struct FlashAttention;

/// What a softmax sum this rule schedules reads, and over which axes.
struct Attention {
    queries: TensorParamId,
    keys: TensorParamId,
    values: TensorParamId,
    /// The spatial axes other than the queries' and the elements': the
    /// batch and heads.
    batch: Vec<IterVarId>,
    query: IterVarId,
    elements: IterVarId,
    key: IterVarId,
    depth: IterVarId,
    instruction: MmaInstruction,
}

impl ScheduleRule for FlashAttention {
    fn name(&self) -> &'static str {
        "flash_attention"
    }

    fn applies(&self, compute: &ComputeDef, target: &Target) -> bool {
        attention(compute, target).is_some()
    }

    fn space(&self) -> SearchSpace {
        SearchSpace::new(vec![WARPS, KEY_TILE, STAGES])
    }

    /// The default tiles, or the smallest where none fit, pipelined over two
    /// stages.
    fn default_point(&self, compute: &Arc<ComputeDef>, target: &Target) -> Point {
        let tiles = attention(compute, target)
            .and_then(|found| default_tiles(compute, &found, target))
            .unwrap_or(BlockTiles { warps: 1, key_step: TILE });
        Point::new(vec![tiles.warps, tiles.key_step, PIPELINED])
    }

    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        target: &Target,
    ) -> Result<(), RuleError> {
        let [warps, key_tile, stages] = values(self.name(), &self.space(), point)?;
        let not_applicable = || RuleError::NotApplicable { rule: self.name() };
        let found = attention(schedule.compute(), target).ok_or_else(not_applicable)?;
        Ok(flash(schedule, (&found, target), [warps, key_tile, stages])?)
    }
}

/// Whether `compute` is a softmax sum this rule schedules whose queries,
/// keys, depth and elements its smallest tiles divide, some of its tiles
/// fitting `target`'s shared memory.
pub(crate) fn is_default(compute: &ComputeDef, target: &Target) -> bool {
    let Some(found) = attention(compute, target) else { return false };
    let extent = |axis: IterVarId| compute.iter_vars()[axis].extent.get();
    extent(found.depth).is_multiple_of(TILE)
        && extent(found.elements).is_multiple_of(ELEMENTS)
        && default_tiles(compute, &found, target).is_some()
}

/// A block's share of attention.
#[derive(Clone, Copy)]
struct BlockTiles {
    /// Its warps, each 16 queries.
    warps: u64,
    /// The keys it stages each step.
    key_step: u64,
}

/// The most warps, and for them the longest step of keys up to
/// `DEFAULT_KEY_STEP`, that divide the queries and keys, so no tile
/// overhangs, and whose staged tiles fit `target`'s shared memory.
fn default_tiles(compute: &ComputeDef, found: &Attention, target: &Target) -> Option<BlockTiles> {
    let extent = |axis: IterVarId| compute.iter_vars()[axis].extent.get();
    let (queries, keys) = (extent(found.query), extent(found.key));
    let warps = WARPS.values.iter().rev().filter(|&&warps| queries.is_multiple_of(warps * TILE));
    let steps = KEY_TILE
        .values
        .iter()
        .rev()
        .filter(|&&step| step <= DEFAULT_KEY_STEP && keys.is_multiple_of(step));
    let shared = ByteSize::new(u64::from(target.limits().block.smem.get()));
    warps
        .flat_map(|&warps| steps.clone().map(move |&key_step| BlockTiles { warps, key_step }))
        .find(|&tiles| staged_bytes(compute, found, tiles) <= shared)
}

/// The bytes of a block's staged tiles: Q's rows once, and one step of K
/// and V.
fn staged_bytes(compute: &ComputeDef, found: &Attention, tiles: BlockTiles) -> ByteSize {
    let extent = |axis: IterVarId| compute.iter_vars()[axis].extent.get();
    let (depth, elements) = (extent(found.depth), extent(found.elements));
    let queries = depth.saturating_mul(tiles.warps * TILE);
    let step = depth.saturating_add(elements).saturating_mul(tiles.key_step);
    let element = ByteDType::holding(compute.inputs()[found.queries].dtype).element_size().get();
    ByteSize::new(queries.saturating_add(step).saturating_mul(element))
}

/// The nest: batch and query blocks on `blockIdx.x`, `warps` warps of 16
/// rows on `threadIdx.y`, one iteration over all the keys staging Q, steps
/// of `key_tile` keys staging K and V, then steps of 16 keys, of the depth
/// and of 8 elements, then the tile; the staged tiles swizzled.
fn flash(
    schedule: &mut Schedule<Open>,
    (found, target): (&Attention, &Target),
    [warps, key_tile, stages]: [u64; 3],
) -> Result<(), ScheduleError> {
    let batch: Vec<LoopId> =
        found.batch.iter().map(|&axis| own_loop(schedule, axis)).collect::<Result<_, _>>()?;
    let [query, elements, key, depth] =
        [found.query, found.elements, found.key, found.depth].map(|axis| own_loop(schedule, axis));
    let [blocks, warp, m] = parts(schedule, query?, &[warps, TILE])?;
    let [element_steps, n] = parts(schedule, elements?, &[ELEMENTS])?;
    let steps = schedule.compute().iter_vars()[found.key].extent.get().div_ceil(key_tile);
    let [once, key_steps, key_tiles, k] = parts(schedule, key?, &[steps, key_tile / TILE, TILE])?;
    let [depth_steps, depth] = parts(schedule, depth?, &[TILE])?;
    let mut order = batch.clone();
    order.extend([
        blocks,
        warp,
        once,
        key_steps,
        key_tiles,
        depth_steps,
        element_steps,
        m,
        n,
        k,
        depth,
    ]);
    schedule.apply(Primitive::Reorder { order })?;
    let grid: Vec<LoopId> = batch.into_iter().chain([blocks]).collect();
    if let Some(grid) = fused(schedule, &grid)? {
        bind(schedule, grid, ThreadAxis::BlockX)?;
    }
    bind(schedule, warp, ThreadAxis::ThreadY)?;
    schedule.apply(Primitive::CacheRead { tensor: found.queries, at: once })?;
    for tensor in [found.keys, found.values] {
        schedule.apply(Primitive::CacheRead { tensor, at: key_steps })?;
    }
    swizzle_tiles(schedule, &[found.queries, found.keys, found.values])?;
    for loop_ in [key_tiles, depth_steps, element_steps] {
        schedule.apply(Primitive::Unroll { loop_ })?;
    }
    let stages = u32::try_from(stages).ok().and_then(StageCount::new);
    pipeline_step(schedule, (key_steps, stages), target)?;
    schedule.apply(Primitive::Tensorize { m, n, k, instruction: found.instruction })
}

/// `compute` as attention this rule schedules: a softmax sum whose logit
/// sums the product of a load of Q and a load of K over one axis, and
/// whose value is a load of V, all of one half-precision type `target`
/// has an `m16n8k16` for with an f32 sum.
///
/// Each axis is found by what reads it, not where: the query is the one
/// spatial axis Q reads and K does not, the elements the one V reads and Q
/// does not, the rest of the spatial axes the batch. So Q, K and V may be
/// indexed in any order, and a head and its element may share one index,
/// as packed attention reads `head * size + element`.
fn attention(compute: &ComputeDef, target: &Target) -> Option<Attention> {
    let reduction = compute.outputs().first()?.expr.reduction()?;
    let TensorExpr::SoftmaxSum { axis: key, logit, value, .. } = reduction else { return None };
    let TensorExpr::Reduce { op: ReduceOp::Sum, axes, body } = logit.reduction()? else {
        return None;
    };
    let [depth] = axes[..] else { return None };
    let TensorExpr::Binary(BinaryOp::Mul, first, second) = body.as_ref() else { return None };
    let (first, second, values) = (load(first)?, load(second)?, load(value)?);
    let dtype = compute.inputs()[first.0].dtype;
    let same = [second.0, values.0].iter().all(|&tensor| compute.inputs()[tensor].dtype == dtype);
    let instruction = half_mma(target, dtype).filter(|_| same)?;
    let reads_key = |index: &[ptxc_loop::ExprId]| axes_of(compute, index).contains(key);
    let (queries, keys) = if reads_key(&second.1) { (first, second) } else { (second, first) };
    let (query_axes, key_axes) = (axes_of(compute, &queries.1), axes_of(compute, &keys.1));
    let query =
        only(query_axes.iter().copied().filter(|axis| !key_axes.contains(axis) && *axis != depth))?;
    let value_axes = axes_of(compute, &values.1);
    let elements =
        only(value_axes.into_iter().filter(|axis| axis != key && !query_axes.contains(axis)))?;
    let spatial = compute.iter_vars().iter_enumerated();
    let batch = spatial
        .filter(|(axis, iter)| {
            iter.kind == ptxc_loop::IterKind::Spatial && ![query, elements].contains(axis)
        })
        .map(|(axis, _)| axis)
        .collect();
    Some(Attention {
        queries: queries.0,
        keys: keys.0,
        values: values.0,
        batch,
        query,
        elements,
        key: *key,
        depth,
        instruction,
    })
}

/// The one axis of `axes`, if there is exactly one.
fn only(mut axes: impl Iterator<Item = IterVarId>) -> Option<IterVarId> {
    let axis = axes.next()?;
    axes.next().is_none().then_some(axis)
}

/// The tensor `expr` loads, widened by a cast if at all, and its index.
fn load(expr: &TensorExpr) -> Option<(TensorParamId, Vec<ptxc_loop::ExprId>)> {
    let read = match expr {
        TensorExpr::Cast { value, .. } => value.as_ref(),
        other => other,
    };
    match read {
        TensorExpr::Load { tensor, index, padding: None } => Some((*tensor, index.clone())),
        _ => None,
    }
}

/// Every axis `index` reads, in any of its expressions.
fn axes_of(compute: &ComputeDef, index: &[ptxc_loop::ExprId]) -> Vec<IterVarId> {
    index
        .iter()
        .flat_map(|&expr| compute.exprs().vars(expr))
        .filter_map(|var| match compute.vars()[var] {
            IndexVar::Iter(axis) => Some(axis),
            IndexVar::Loaded { .. } => None,
        })
        .collect()
}

/// `target`'s `m16n8k16` of `dtype`, f16 or bf16, with an f32 sum.
fn half_mma(target: &Target, dtype: DType) -> Option<MmaInstruction> {
    let half = matches!(dtype, DType::F16 | DType::Bf16);
    let fits = |mma: &&MmaInstruction| {
        mma.multiplicands == dtype
            && mma.accumulator == DType::F32
            && mma.shape.m.get() == TILE
            && mma.shape.n.get() == ELEMENTS
            && mma.shape.k.get() == TILE
    };
    target.mma().iter().find(fits).copied().filter(|_| half)
}
