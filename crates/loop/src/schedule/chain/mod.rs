//! Stages computed at a loop of their chain's root, so one kernel runs a
//! chain of them, as TVM's `compute_at` and Halide's `compute_at` place a
//! producer inside a loop of its consumer.

mod error;
mod validate;

pub use error::{AttachError, ChainScheduleError};

use super::{LoopId, Open, Schedule};
use crate::compute::{ChainStageId, ComputeChain};
use crate::expr::ExprArena;
use crate::lower::{AttachedAt, Region, infer_regions};
use ptxc_core::Dim;
use std::sync::Arc;

/// A stage computed at loop `at` of the root, and its schedule over the
/// region the stages reading it read in one iteration of `at`.
#[derive(Clone, Debug)]
pub struct Attached<S> {
    stage: ChainStageId,
    at: LoopId,
    region: Region,
    schedule: Schedule<S>,
}

impl<S> Attached<S> {
    /// The stage.
    pub const fn stage(&self) -> ChainStageId {
        self.stage
    }

    /// The root's loop it is computed at.
    pub const fn at(&self) -> LoopId {
        self.at
    }

    /// The region's extent along each of the stage's output coordinates.
    pub fn region(&self) -> &[Dim] {
        &self.region.extents
    }

    /// The region: its extents, and where it starts along each output
    /// coordinate, over the root's loops outside `at`, in its chain
    /// schedule's arena.
    pub(crate) const fn region_box(&self) -> &Region {
        &self.region
    }

    /// Its schedule over its region.
    pub const fn schedule(&self) -> &Schedule<S> {
        &self.schedule
    }
}

/// How a chain's stages run in one kernel: the root's schedule, fixed
/// before any stage is placed in it, and each other stage computed at one
/// of its loops, readers before the stages they read.
#[derive(Clone, Debug)]
pub struct ChainSchedule<S> {
    chain: Arc<ComputeChain>,
    root: Schedule<S>,
    attached: Vec<Attached<S>>,
    /// The root's index arena, extended with the regions' origins.
    exprs: ExprArena,
}

impl ChainSchedule<Open> {
    /// `chain` with `root`, its root stage's schedule, and no stage placed
    /// in it yet. The root's loops cannot change after this: a region is
    /// inferred from them.
    pub fn new(chain: Arc<ComputeChain>, root: Schedule<Open>) -> Result<Self, AttachError> {
        let root_compute = chain.stages()[chain.root()].compute();
        if !std::ptr::eq(Arc::as_ptr(root_compute), root.compute()) {
            return Err(AttachError::NotRootSchedule);
        }
        let exprs = root.loops().exprs().clone();
        Ok(Self { chain, root, attached: Vec::new(), exprs })
    }

    /// Computes `stage` at the root's loop `at`, over the region its
    /// readers read in one iteration of `at`, and returns its schedule to
    /// shape. Every stage reading it must be placed already.
    pub fn compute_at(
        &mut self,
        stage: ChainStageId,
        at: LoopId,
    ) -> Result<&mut Schedule<Open>, AttachError> {
        self.check_attachable(stage, at)?;
        let mut placed: Vec<AttachedAt> = self
            .attached
            .iter()
            .map(|found| AttachedAt { stage: found.stage, at: found.at })
            .collect();
        placed.push(AttachedAt { stage, at });
        let (exprs, mut regions) = infer_regions(&self.chain, self.root.loops(), &placed)?;
        let region = regions.pop().unwrap_or_default();
        for (found, inferred) in self.attached.iter_mut().zip(regions) {
            found.region = inferred;
        }
        self.exprs = exprs;
        let compute = Arc::clone(self.chain.stages()[stage].compute());
        let schedule = Schedule::attached(compute, &region.extents);
        self.attached.push(Attached { stage, at, region, schedule });
        let last = self.attached.len() - 1;
        Ok(&mut self.attached[last].schedule)
    }

    /// Fails unless `stage` may be computed at `at`: not the root, not
    /// placed already, read only by placed stages, and `at` in the root's
    /// nest.
    fn check_attachable(&self, stage: ChainStageId, at: LoopId) -> Result<(), AttachError> {
        if stage == self.chain.root() {
            return Err(AttachError::Root);
        }
        if self.attached.iter().any(|found| found.stage == stage) {
            return Err(AttachError::AttachedTwice(stage));
        }
        let placed = |reader: ChainStageId| {
            reader == self.chain.root() || self.attached.iter().any(|found| found.stage == reader)
        };
        if let Some((reader, _)) =
            self.chain.readers(stage).into_iter().find(|&(reader, _)| !placed(reader))
        {
            return Err(AttachError::ReaderNotAttached { stage, reader });
        }
        if !self.root.loops().nest().contains(&at) {
            return Err(AttachError::NotInNest(at));
        }
        Ok(())
    }
}

impl<S> ChainSchedule<S> {
    /// The chain.
    pub const fn chain(&self) -> &Arc<ComputeChain> {
        &self.chain
    }

    /// The root stage's schedule.
    pub const fn root(&self) -> &Schedule<S> {
        &self.root
    }

    /// The stages computed at the root's loops, in the order they were
    /// placed: readers before the stages they read.
    pub fn attached(&self) -> &[Attached<S>] {
        &self.attached
    }

    /// The arena the regions' origins are in: the root's, extended.
    pub(crate) const fn exprs(&self) -> &ExprArena {
        &self.exprs
    }
}
