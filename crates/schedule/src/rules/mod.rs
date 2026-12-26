//! The schedule rules, one per kernel family.

pub(crate) mod attention_shape;
pub(crate) mod conv_implicit_gemm;
pub(crate) mod elementwise;
pub(crate) mod flash;
pub(crate) mod key_warps;
pub(crate) mod matmul_loops;
pub(crate) mod matmul_mma;
pub(crate) mod matmul_shape;
pub(crate) mod matmul_simt;
pub(crate) mod products;
pub(crate) mod reduction;
pub(crate) mod row_chain;
pub(crate) mod softmax;
pub(crate) mod warp_gemv;

use crate::rule::{RuleError, ScheduleRule, values};
use crate::space::{Knob, Point, SearchSpace};
use ptxc_core::{Layout, Rank};
use ptxc_loop::ComputeDef;
use ptxc_loop::{
    IterKind, IterVarId, LoopId, Open, Primitive, Schedule, ScheduleError, SplitFactor, ThreadAxis,
};
use ptxc_target::Target;
use std::sync::Arc;

/// The threads a default block has: a multiple of the warp size that
/// leaves room for several blocks on an SM.
pub(crate) const BLOCK_THREADS: u64 = 256;

/// The threads a block of the elementwise and reduction rules may have:
/// whole warps, up to a block's limit.
pub(crate) const THREADS: Knob = Knob { name: "threads", values: &[32, 64, 128, 256, 512, 1024] };

/// The blocks a grid of large tiles needs to keep a GPU busy: about one per
/// SM of a mid-range Ada part, hand-picked from the sweep until tuning
/// measures each device.
pub(crate) const FULL_GRID: u64 = 32;

/// The blocks of small tiles the GPU holds at once: three on each SM, as
/// their shared memory allows, hand-picked from the sweep until tuning
/// measures each device.
pub(crate) const RESIDENT_GRID: u64 = 3 * FULL_GRID;

/// `loops`, adjacent in the nest, fused into one; `None` when there are
/// none.
fn fused(schedule: &mut Schedule<Open>, loops: &[LoopId]) -> Result<Option<LoopId>, ScheduleError> {
    match loops {
        [] => Ok(None),
        [only] => Ok(Some(*only)),
        _ => schedule.fuse(loops.to_vec()).map(Some),
    }
}

/// The loops of the spatial axes, each output axis the spatial axis of its
/// position, in the order the first output stores them, slowest first: the
/// order whose fused loop steps along memory (D92, D139).
fn spatial_in_memory_order(schedule: &Schedule<Open>) -> Result<Vec<LoopId>, ScheduleError> {
    let compute = schedule.compute();
    let spatial: Vec<IterVarId> = compute
        .iter_vars()
        .iter_enumerated()
        .filter(|(_, axis)| axis.kind == IterKind::Spatial)
        .map(|(id, _)| id)
        .collect();
    let layout = compute.outputs().first().map_or(Layout::RowMajor, |output| output.layout);
    let order = layout.memory_order(Rank::new(spatial.len()));
    order.iter().map(|axis| matmul_loops::own_loop(schedule, spatial[axis.index()])).collect()
}

/// `id` split into an outer loop and an inner one of at most `width`
/// iterations; `None` for an empty loop, which cannot be bound.
fn split_by(
    schedule: &mut Schedule<Open>,
    id: LoopId,
    width: u64,
) -> Result<Option<[LoopId; 2]>, ScheduleError> {
    let extent = schedule.loops().loops()[id].extent.get();
    let Some(factor) = SplitFactor::new(width.min(extent)) else { return Ok(None) };
    match schedule.split(id, vec![factor])?[..] {
        [outer, inner] => Ok(Some([outer, inner])),
        _ => Err(ScheduleError::EmptySplit),
    }
}

/// `id` split onto `blockIdx.x` and `threadIdx.x`, `threads` threads to a
/// block. An empty loop stays serial, as it cannot be bound.
fn spread_over_blocks(
    schedule: &mut Schedule<Open>,
    id: LoopId,
    threads: u64,
) -> Result<(), ScheduleError> {
    let Some([blocks, threads]) = split_by(schedule, id, threads)? else { return Ok(()) };
    bind(schedule, blocks, ThreadAxis::BlockX)?;
    bind(schedule, threads, ThreadAxis::ThreadX)
}

fn bind(schedule: &mut Schedule<Open>, id: LoopId, axis: ThreadAxis) -> Result<(), ScheduleError> {
    schedule.apply(Primitive::Bind { loop_: id, axis })
}

/// A rule whose one knob is its blocks' threads: the elementwise and the
/// reduction rules.
pub(crate) struct ThreadsRule {
    name: &'static str,
    applies: fn(&ComputeDef) -> bool,
    schedule: fn(&mut Schedule<Open>, u64) -> Result<(), ScheduleError>,
}

/// Every spatial loop fused and spread over blocks.
pub(crate) const ELEMENTWISE: ThreadsRule = ThreadsRule {
    name: "elementwise",
    applies: elementwise::is_elementwise,
    schedule: elementwise::flatten_over_blocks,
};

/// A thread per output, reducing it serially (D73).
pub(crate) const THREAD_PER_OUTPUT: ThreadsRule = ThreadsRule {
    name: "thread_per_output",
    applies: reduction::reduces_untiled,
    schedule: reduction::one_thread_per_output,
};

/// A block per output row, its threads combining through shared memory.
pub(crate) const BLOCK_PER_ROW: ThreadsRule = ThreadsRule {
    name: "block_per_row",
    applies: reduction::reduces_untiled,
    schedule: reduction::one_block_per_row,
};

/// A thread per softmax sum's row, passing over the keys once (D111).
pub(crate) const THREAD_PER_ROW: ThreadsRule = ThreadsRule {
    name: "thread_per_row",
    applies: softmax::is_softmax_sum,
    schedule: softmax::one_thread_per_row,
};

impl ScheduleRule for ThreadsRule {
    fn name(&self) -> &'static str {
        self.name
    }

    fn applies(&self, compute: &ComputeDef, _target: &Target) -> bool {
        (self.applies)(compute)
    }

    fn space(&self) -> SearchSpace {
        SearchSpace::new(vec![THREADS])
    }

    fn default_point(&self, _compute: &Arc<ComputeDef>, _target: &Target) -> Point {
        Point::new(vec![BLOCK_THREADS])
    }

    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        _target: &Target,
    ) -> Result<(), RuleError> {
        let [threads] = values(self.name, &self.space(), point)?;
        Ok((self.schedule)(schedule, threads)?)
    }
}
