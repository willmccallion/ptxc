//! Reductions: one block per output row, its threads striding along the
//! row and combining their partial results in shared memory, or, for a
//! row no longer than a warp, one thread per output element.

use super::conv_implicit_gemm::implicit_gemm;
use super::matmul_shape::product;
use super::softmax::is_softmax_sum;
use super::{bind, fused, spatial_in_memory_order, split_by, spread_over_blocks};
use ptxc_loop::{
    ComputeDef, IterKind, LoopId, LoopKind, Open, Primitive, Schedule, ScheduleError, ThreadAxis,
};

/// Fuses the spatial loops, ordered as the output stores its axes, into
/// one spread over blocks of `threads` threads, each thread reducing its
/// own output serially: as Ansor's cross-thread reduction rule leaves a
/// reduction no longer than a warp to one thread, which sums it faster than
/// a block can share it (D73). Consecutive threads write consecutive
/// addresses in any layout (D139).
pub(crate) fn one_thread_per_output(
    schedule: &mut Schedule<Open>,
    threads: u64,
) -> Result<(), ScheduleError> {
    let (_, reduced) = by_kind(schedule);
    let spatial = spatial_in_memory_order(schedule)?;
    let order = [&spatial[..], &reduced[..]].concat();
    if order != schedule.loops().nest() {
        schedule.apply(Primitive::Reorder { order })?;
    }
    let Some(outputs) = fused(schedule, &spatial)? else { return Ok(()) };
    spread_over_blocks(schedule, outputs, threads)
}

/// Fuses the spatial loops into rows, each bound to a block, and the
/// reduction loops into one, split so `threads` threads on `threadIdx.x`
/// take consecutive elements and a tree combines their partial results.
/// An empty output, or an empty row, stays serial, as an empty loop cannot
/// be bound.
pub(crate) fn one_block_per_row(
    schedule: &mut Schedule<Open>,
    threads: u64,
) -> Result<(), ScheduleError> {
    let (spatial, reduced) = by_kind(schedule);
    if let Some(rows) = fused(schedule, &spatial)? {
        // No output rows, no work: the kernel stays serial.
        if extent(schedule, rows) == 0 {
            return Ok(());
        }
        bind(schedule, rows, ThreadAxis::BlockX)?;
    }
    let Some(row) = fused(schedule, &reduced)? else { return Ok(()) };
    let Some([_, lanes]) = split_by(schedule, row, threads)? else { return Ok(()) };
    bind(schedule, lanes, ThreadAxis::ThreadX)
}

/// The nest's spatial loops and reduction loops, each in nest order.
pub(super) fn by_kind(schedule: &Schedule<Open>) -> (Vec<LoopId>, Vec<LoopId>) {
    let loops = schedule.loops().loops();
    schedule.loops().nest().iter().partition(|&&id| loops[id].kind == LoopKind::Spatial)
}

fn extent(schedule: &Schedule<Open>, id: LoopId) -> u64 {
    schedule.loops().loops()[id].extent.get()
}

/// Whether `compute` reduces, and is no matrix product or convolution,
/// which the tiled rules take, and no softmax sum, which its own rule
/// takes.
pub(crate) fn reduces_untiled(compute: &ComputeDef) -> bool {
    let reduces = compute.iter_vars().iter().any(|axis| axis.kind == IterKind::Reduce);
    reduces
        && product(compute).is_none()
        && implicit_gemm(compute).is_none()
        && !is_softmax_sum(compute)
}
