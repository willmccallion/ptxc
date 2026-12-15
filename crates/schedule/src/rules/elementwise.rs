//! Elementwise and injective kernels: every spatial loop fused into one,
//! split into blocks of threads.

use super::{fused, spatial_in_memory_order, spread_over_blocks};
use ptxc_loop::{ComputeDef, IterKind, Open, Primitive, Schedule, ScheduleError};

/// Fuses the nest into one loop spread over blocks of `threads` threads,
/// its loops first ordered as the output stores its axes, so consecutive
/// threads write consecutive addresses in any layout (D92, D139).
pub(crate) fn flatten_over_blocks(
    schedule: &mut Schedule<Open>,
    threads: u64,
) -> Result<(), ScheduleError> {
    let order = spatial_in_memory_order(schedule)?;
    if order != schedule.loops().nest() {
        schedule.apply(Primitive::Reorder { order: order.clone() })?;
    }
    let Some(flat) = fused(schedule, &order)? else { return Ok(()) };
    spread_over_blocks(schedule, flat, threads)
}

/// Whether `compute` reduces nothing.
pub(crate) fn is_elementwise(compute: &ComputeDef) -> bool {
    compute.iter_vars().iter().all(|axis| axis.kind == IterKind::Spatial)
}
