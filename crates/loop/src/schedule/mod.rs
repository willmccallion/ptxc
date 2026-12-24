//! `Schedule<S>`: a loop tree being transformed (`Open`) or checked (`Validated`).

mod append;
mod apply;
mod chain;
mod error;
mod loop_tree;
mod primitive;
mod staged_output;
mod trace;
mod validate;
mod validate_caches;
mod validate_softmax;
mod validate_softmax_tile;
mod validate_softmax_warps;
mod validate_tensorize;

pub(crate) use apply::cache::shared_read;
pub use chain::{AttachError, Attached, ChainSchedule, ChainScheduleError};
pub use error::ScheduleError;
pub(crate) use loop_tree::CacheId;
pub use loop_tree::{
    CacheRead, Guard, LocalCache, Loop, LoopAnnotation, LoopId, LoopKind, LoopTree, Reindexed,
    Tensorized,
};
pub use primitive::{Primitive, RowPadding, SplitFactor, StageCount, ThreadAxis};
pub use staged_output::{OutputWrite, StagingError};
pub(crate) use staged_output::{ROW_PADDING_WORDS, StagedTile};
pub use trace::Trace;
pub use validate::Validated;
pub(crate) use validate::{TensorTile, WARP_LANES};
pub use validate_softmax::SoftmaxSumError;
pub(crate) use validate_softmax_tile::TensorizedSoftmax;
pub(crate) use validate_tensorize::{Operand, TensorizedProduct};

use crate::compute::{ComputeDef, TensorParamId};
use ptxc_core::{ByteDType, ByteSize, Dim};
use std::sync::Arc;

/// A schedule being built: primitives can still be applied.
#[derive(Clone, Copy, Debug)]
pub struct Open;

/// How a compute definition's loops run, as a loop tree and the trace of
/// primitives that shaped it (D4). The state `S` says what may be done
/// next, and holds what reaching it established.
#[derive(Clone, Debug)]
pub struct Schedule<S> {
    compute: Arc<ComputeDef>,
    loops: LoopTree,
    trace: Trace,
    state: S,
}

impl Schedule<Open> {
    /// The default nest: one serial loop per axis, spatial axes outermost.
    pub fn new(compute: Arc<ComputeDef>) -> Self {
        let loops = LoopTree::new(&compute);
        Self { compute, loops, trace: Trace::new(), state: Open }
    }

    /// The default nest over a region of `compute`'s domain, `region` long
    /// along each spatial axis: a stage's schedule inside the loop of its
    /// chain's root it is computed at.
    pub(crate) fn attached(compute: Arc<ComputeDef>, region: &[Dim]) -> Self {
        let loops = LoopTree::over_region(&compute, region);
        Self { compute, loops, trace: Trace::new(), state: Open }
    }

    /// The schedule `trace` builds from the default nest.
    pub fn replay(compute: Arc<ComputeDef>, trace: &Trace) -> Result<Self, ScheduleError> {
        let mut schedule = Self::new(compute);
        for step in trace.steps() {
            schedule.apply(step.clone())?;
        }
        Ok(schedule)
    }

    /// Applies `step` and records it; a rejected step changes nothing.
    pub fn apply(&mut self, step: Primitive) -> Result<(), ScheduleError> {
        match step {
            Primitive::Split { loop_, factors } => self.split(loop_, factors).map(drop),
            Primitive::Fuse { loops } => self.fuse(loops).map(drop),
            Primitive::Reorder { ref order } => {
                self.record(step.clone(), |tree| tree.reorder(order))
            }
            Primitive::Bind { loop_, axis } => self.record(step, |tree| tree.bind(loop_, axis)),
            Primitive::Unroll { loop_ } => self.record(step, |tree| tree.unroll(loop_)),
            Primitive::Vectorize { loop_ } => self.record(step, |tree| tree.vectorize(loop_)),
            Primitive::Tensorize { m, n, k, instruction } => {
                self.record(step, |tree| tree.tensorize([m, n, k], instruction))
            }
            Primitive::CacheRead { tensor, at } => {
                let compute = Arc::clone(&self.compute);
                self.record(step, |tree| tree.cache_read(&compute, tensor, at))
            }
            Primitive::CacheLocal { tensor, at } => {
                let compute = Arc::clone(&self.compute);
                self.record(step, |tree| tree.cache_local(&compute, tensor, at))
            }
            Primitive::Reindex { tensor, ref groups } => {
                let compute = Arc::clone(&self.compute);
                self.record(step.clone(), |tree| tree.reindex(&compute, tensor, groups))
            }
            Primitive::Swizzle { tensor, swizzle } => {
                let compute = Arc::clone(&self.compute);
                self.record(step, |tree| tree.swizzle(&compute, tensor, swizzle))
            }
            Primitive::PadRows { tensor, padding } => {
                let compute = Arc::clone(&self.compute);
                self.record(step, |tree| tree.pad_rows(&compute, tensor, padding))
            }
            Primitive::Widen { tensor } => {
                let compute = Arc::clone(&self.compute);
                self.record(step, |tree| tree.widen(&compute, tensor))
            }
            Primitive::Pipeline { loop_, stages } => {
                self.record(step, |tree| tree.pipeline(loop_, stages))
            }
            Primitive::StageOutput => self.record(step, LoopTree::stage_output),
        }
    }

    /// Splits `loop_` by `factors` (see `Primitive::Split`) and returns the
    /// parts, outermost first.
    pub fn split(
        &mut self,
        loop_: LoopId,
        factors: Vec<SplitFactor>,
    ) -> Result<Vec<LoopId>, ScheduleError> {
        let parts = self.loops.split(loop_, &factors)?;
        self.trace.push(Primitive::Split { loop_, factors });
        Ok(parts)
    }

    /// Fuses `loops` (see `Primitive::Fuse`) and returns the fused loop.
    pub fn fuse(&mut self, loops: Vec<LoopId>) -> Result<LoopId, ScheduleError> {
        let fused = self.loops.fuse(&loops)?;
        self.trace.push(Primitive::Fuse { loops });
        Ok(fused)
    }

    fn record(
        &mut self,
        step: Primitive,
        apply: impl FnOnce(&mut LoopTree) -> Result<(), ScheduleError>,
    ) -> Result<(), ScheduleError> {
        apply(&mut self.loops)?;
        self.trace.push(step);
        Ok(())
    }
}

impl<S> Schedule<S> {
    /// The extents of `tensor`'s staged tile, per axis of the input, if it
    /// is staged and its index grows affinely over the loops the tile
    /// spans.
    pub fn staged_extents(&self, tensor: TensorParamId) -> Result<Option<Vec<Dim>>, ScheduleError> {
        let extents = crate::lower::tile_extents(&self.compute, &self.loops)?;
        let mut staged = self.loops.caches().iter().zip(extents);
        Ok(staged.find(|(cache, _)| cache.tensor == tensor).map(|(_, tile)| tile))
    }

    /// The type `tensor`'s staged tile holds its elements in, if it is
    /// staged.
    pub fn staged_dtype(&self, tensor: TensorParamId) -> Option<ByteDType> {
        self.loops.caches().iter().find(|cache| cache.tensor == tensor).map(|cache| cache.held)
    }

    /// The bytes of one copy of every staged tile, each as its buffer
    /// stores it, rows padded.
    pub fn staged_bytes(&self) -> Result<ByteSize, ScheduleError> {
        self.staged_bytes_where(|_| true)
    }

    /// The bytes of one copy of every tile staged at loop `at`: what one
    /// stage of a pipeline over it takes of shared memory.
    pub fn staged_bytes_at(&self, at: LoopId) -> Result<ByteSize, ScheduleError> {
        self.staged_bytes_where(|staged_at| staged_at == at)
    }

    /// The bytes of one copy of every tile staged at a loop `counted`
    /// accepts.
    fn staged_bytes_where(
        &self,
        counted: impl Fn(LoopId) -> bool,
    ) -> Result<ByteSize, ScheduleError> {
        let extents = crate::lower::tile_extents(&self.compute, &self.loops)?;
        let staged = self.loops.caches().iter().zip(&extents);
        let mut bytes: u64 = 0;
        for (cache, extents) in staged.filter(|(cache, _)| counted(cache.at)) {
            let tile = validate_caches::tile_bytes(cache, extents);
            bytes = tile
                .and_then(|tile| bytes.checked_add(tile))
                .ok_or(ScheduleError::ExtentOverflow)?;
        }
        Ok(ByteSize::new(bytes))
    }

    /// The compute definition scheduled.
    pub fn compute(&self) -> &ComputeDef {
        &self.compute
    }

    /// The loop nest.
    pub const fn loops(&self) -> &LoopTree {
        &self.loops
    }

    /// The primitives applied, in order.
    pub const fn trace(&self) -> &Trace {
        &self.trace
    }
}
