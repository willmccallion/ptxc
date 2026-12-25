//! Lowers a validated schedule to a `LoweredKernel`.

mod block_reduce;
mod cache;
mod chain;
mod combine;
mod context;
mod cross_thread;
mod drain;
mod elementwise;
mod fill;
mod guards;
mod local;
mod packed;
mod padding;
mod parts;
mod peel;
mod pipeline;
mod reduction;
mod region;
mod reindex;
mod run_registers;
mod softmax;
mod source;
mod substitute;
mod tensorize;
mod value;
mod warp_reduce;
mod widened_fill;

use crate::compute::TensorExpr;
use crate::schedule::{LoopAnnotation, LoopKind, LoopTree, Schedule, TensorTile, Validated};
use crate::stmt::{LaunchShape, LoweredKernel, MemScope, Stmt};
pub(crate) use cache::{slots_at, stored_extents, tile_extents, widened_read};
use context::Lowerer;
pub(crate) use local::local_extents;
use parts::KernelParts;
use ptxc_core::KernelName;
use ptxc_target::{BlockCount, SmemBytes, ThreadsPerBlock};
pub(crate) use region::{AttachedAt, Region, infer_regions};
pub(crate) use tensorize::{operand_layout, tile_steps_with};

impl Schedule<Validated> {
    /// The schedule as an explicit loop nest: bound loops become grid and
    /// block indices, guards become `If`s, and a reduction is accumulated
    /// per thread and, when bound to threads, combined in shared memory.
    pub fn lower(&self) -> LoweredKernel {
        let tree = self.loops();
        let mut parts = KernelParts::of(tree);
        let body = Lowerer::new(&mut parts, self.compute(), tree).schedule_body(self);
        assemble(self.compute().name().as_str(), parts, launch_shape(tree), body)
    }
}

impl Lowerer<'_, '_> {
    /// The nest `schedule`, the stage's, lowers to, its tiles staged. Its
    /// loops are read from the lowerer's tree, which numbers them in the
    /// kernel.
    pub(super) fn schedule_body(&mut self, schedule: &Schedule<Validated>) -> Stmt {
        let tree = self.tree;
        self.stage(schedule.tiles(), schedule.threads());
        self.stage_locals(schedule.locals());
        let reduction = schedule
            .compute()
            .outputs()
            .first()
            .and_then(|output| output.expr.reduction())
            .cloned();
        let shared = tree.nest().iter().copied().find(|&id| {
            let found = &tree.loops()[id];
            found.kind == LoopKind::Reduce && matches!(found.annotation, LoopAnnotation::Bound(_))
        });
        match (&reduction, shared, schedule.tensor()) {
            (None, _, _) => self.elementwise(),
            (
                Some(TensorExpr::SoftmaxSum { axis, logit, visible, .. }),
                _,
                Some(TensorTile::Softmax(tile)),
            ) => self.tensorized_softmax(tile, (*axis, logit, *visible)),
            (Some(TensorExpr::SoftmaxSum { axis, logit, value, visible }), _, _) => {
                self.softmax_sum((*axis, *visible), logit, value)
            }
            (Some(_), _, Some(TensorTile::Product(product))) => self.tensorized(product),
            (Some(reduction), None, _) => self.reduction(reduction),
            (Some(reduction), Some(shared), _) => self.cross_thread(reduction, shared),
        }
    }
}

/// The kernel `name` of `parts` running `body` on `launch`.
fn assemble(name: &str, parts: KernelParts, launch: LaunchShape, body: Stmt) -> LoweredKernel {
    LoweredKernel {
        name: KernelName::new(name),
        smem: shared_bytes(&parts),
        params: parts.params,
        buffers: parts.buffers,
        vars: parts.vars,
        launch,
        body,
        exprs: parts.exprs,
        reuses: parts.reuses,
    }
}

/// The bytes of the shared buffers, but for those reusing another's.
fn shared_bytes(parts: &KernelParts) -> SmemBytes {
    let bytes: u64 = parts
        .buffers
        .iter_enumerated()
        .filter(|(id, buffer)| {
            matches!(buffer.scope, MemScope::Shared { .. }) && !parts.reuses.contains_key(id)
        })
        .map(|(_, buffer)| buffer)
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
