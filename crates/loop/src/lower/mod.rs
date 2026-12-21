//! Lowers a validated schedule to a `LoweredKernel`.

mod cache;
mod combine;
mod context;
mod cross_thread;
mod elementwise;
mod fill;
mod guards;
mod local;
mod padding;
mod peel;
mod pipeline;
mod reduction;
mod region;
mod reindex;
mod softmax;
mod tensorize;
mod warp_reduce;

use crate::compute::TensorExpr;
use crate::schedule::{LoopAnnotation, LoopKind, LoopTree, Schedule, TensorTile, Validated};
use crate::stmt::{LaunchShape, LoweredKernel, MemScope};
pub(crate) use cache::{slots_at, stored_extents, tile_extents};
use context::{KernelParts, Lowerer};
pub(crate) use local::local_extents;
use ptxc_core::KernelName;
use ptxc_target::{BlockCount, SmemBytes, ThreadsPerBlock};
pub(crate) use region::{AttachedAt, region_extents};
pub(crate) use tensorize::{operand_layout, tile_steps_with};

impl Schedule<Validated> {
    /// The schedule as an explicit loop nest: bound loops become grid and
    /// block indices, guards become `If`s, and a reduction is accumulated
    /// per thread and, when bound to threads, combined in shared memory.
    pub fn lower(&self) -> LoweredKernel {
        let tree = self.loops();
        let mut parts = KernelParts::of(tree);
        let mut lowerer = Lowerer::new(&mut parts, self.compute(), tree);
        lowerer.stage(self.tiles(), self.threads());
        lowerer.stage_locals(self.locals());
        let reduction =
            self.compute().outputs().first().and_then(|output| output.expr.reduction()).cloned();
        let shared = tree.nest().iter().copied().find(|&id| {
            let found = &tree.loops()[id];
            found.kind == LoopKind::Reduce && matches!(found.annotation, LoopAnnotation::Bound(_))
        });
        let body = match (&reduction, shared, self.tensor()) {
            (None, _, _) => lowerer.elementwise(),
            (
                Some(TensorExpr::SoftmaxSum { axis, logit, visible, .. }),
                _,
                Some(TensorTile::Softmax(tile)),
            ) => lowerer.tensorized_softmax(tile, (*axis, logit, *visible)),
            (Some(TensorExpr::SoftmaxSum { axis, logit, value, visible }), _, _) => {
                lowerer.softmax_sum((*axis, *visible), logit, value)
            }
            (Some(_), _, Some(TensorTile::Product(product))) => lowerer.tensorized(product),
            (Some(reduction), None, _) => lowerer.reduction(reduction),
            (Some(reduction), Some(shared), _) => lowerer.cross_thread(reduction, shared),
        };
        let smem = shared_bytes(&parts);
        let launch = launch_shape(tree);
        LoweredKernel {
            name: KernelName::new(self.compute().name().as_str()),
            params: parts.params,
            buffers: parts.buffers,
            vars: parts.vars,
            launch,
            smem,
            body,
            exprs: parts.exprs,
        }
    }
}

/// The bytes of the shared buffers.
fn shared_bytes(parts: &KernelParts) -> SmemBytes {
    let bytes: u64 = parts
        .buffers
        .iter()
        .filter(|buffer| matches!(buffer.scope, MemScope::Shared { .. }))
        .map(|buffer| buffer.size.get().saturating_mul(buffer.dtype.element_size().get()))
        .sum();
    SmemBytes::new(bound_extent(bytes))
}

/// `extent` as a `u32`. Validation bounds every bound loop's extent, and so
/// the block's threads and its shared memory (at most 12 KiB), by the
/// target's limits, which are `u32`s.
pub(super) fn bound_extent(extent: u64) -> u32 {
    u32::try_from(extent).unwrap_or(u32::MAX)
}

fn launch_shape(tree: &LoopTree) -> LaunchShape {
    use crate::schedule::ThreadAxis::{BlockX, BlockY, BlockZ, ThreadX, ThreadY, ThreadZ};
    let count = |axis| bound_extent(tree.axis_extent(axis));
    LaunchShape {
        grid: [BlockX, BlockY, BlockZ].map(|axis| BlockCount::new(count(axis))),
        block: [ThreadX, ThreadY, ThreadZ].map(|axis| ThreadsPerBlock::new(count(axis))),
    }
}
