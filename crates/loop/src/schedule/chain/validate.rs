//! Checks a chain's schedule against a target: each stage's own schedule
//! validates, and the stages run together in one block, as TVM requires of
//! a producer computed at a consumer's loop that both bind the same
//! threads.

use super::{Attached, ChainSchedule, ChainScheduleError};
use crate::compute::ChainStageId;
use crate::schedule::{LoopAnnotation, LoopId, LoopTree, Open, Schedule, ThreadAxis, Validated};
use ptxc_core::{ByteSize, Dim};
use ptxc_target::Target;

/// The axes threads in a block run along.
const THREAD_AXES: [ThreadAxis; 3] =
    [ThreadAxis::ThreadX, ThreadAxis::ThreadY, ThreadAxis::ThreadZ];

impl ChainSchedule<Open> {
    /// The chain's schedule, if every stage but the root is computed at
    /// one of its loops, all of them run on the root's block, and each
    /// stage's own schedule validates on `target`.
    pub fn validate(self, target: &Target) -> Result<ChainSchedule<Validated>, ChainScheduleError> {
        self.check_all_attached()?;
        self.check_root_elementwise()?;
        let root = self.chain.root();
        check_unstaged(root, self.root.loops())?;
        for attached in &self.attached {
            self.check_placed(attached)?;
        }
        self.check_shared_memory(target)?;
        let validate = |stage, schedule: Schedule<Open>| {
            schedule.validate(target).map_err(|error| ChainScheduleError::Stage { stage, error })
        };
        let attached = self
            .attached
            .into_iter()
            .map(|found| {
                let schedule = validate(found.stage, found.schedule)?;
                Ok(Attached { stage: found.stage, at: found.at, region: found.region, schedule })
            })
            .collect::<Result<_, ChainScheduleError>>()?;
        let root = validate(root, self.root)?;
        Ok(ChainSchedule { chain: self.chain, root, attached, exprs: self.exprs })
    }

    /// Fails unless the root stores each point of its nest on its own.
    fn check_root_elementwise(&self) -> Result<(), ChainScheduleError> {
        // NOTE: TVM computes a stage at any loop of a reducing consumer.
        // Lowering a reduction wraps its inner loops once for each of its
        // init, update and write-back, so a stage placed there would run in
        // each; layer norm's and softmax's roots are elementwise.
        let outputs = self.root.compute().outputs();
        if outputs.iter().any(|output| output.expr.reduction().is_some()) {
            return Err(ChainScheduleError::RootReduces);
        }
        Ok(())
    }

    /// Fails unless every stage but the root is computed at a loop.
    fn check_all_attached(&self) -> Result<(), ChainScheduleError> {
        let root = self.chain.root();
        let placed =
            |stage| stage == root || self.attached.iter().any(|found| found.stage == stage);
        let stages = self.chain.stages().iter_enumerated().map(|(stage, _)| stage);
        let mut unplaced = stages.filter(|&stage| !placed(stage));
        unplaced.next().map_or(Ok(()), |stage| Err(ChainScheduleError::NotAttached(stage)))
    }

    /// Fails unless `attached` stages no input and runs on the root's block's
    /// threads, at a loop every thread of the block runs.
    fn check_placed(&self, attached: &Attached<Open>) -> Result<(), ChainScheduleError> {
        let (stage, tree) = (attached.stage, attached.schedule.loops());
        check_unstaged(stage, tree)?;
        let root = self.root.loops();
        if let Some(inside) = threaded_around(root, attached.at) {
            return Err(ChainScheduleError::InsideThreads { stage, inside });
        }
        if let Some(axis) = block_axis(tree) {
            return Err(ChainScheduleError::BlockBound { stage, axis });
        }
        for axis in THREAD_AXES {
            let (threads, root) = (tree.axis_extent(axis), root.axis_extent(axis));
            if threads != root {
                let (threads, root) = (Dim::new(threads), Dim::new(root));
                return Err(ChainScheduleError::Threads { stage, axis, threads, root });
            }
        }
        Ok(())
    }

    /// Fails unless the attached stages' regions together fit the shared
    /// memory a block has.
    fn check_shared_memory(&self, target: &Target) -> Result<(), ChainScheduleError> {
        let mut bytes: u64 = 0;
        for attached in &self.attached {
            let compute = self.chain.stages()[attached.stage].compute();
            let element = compute.outputs()[0].dtype.element_size().get();
            let region =
                attached.region().iter().try_fold(element, |size, dim| size.checked_mul(dim.get()));
            bytes = region.and_then(|region| bytes.checked_add(region)).unwrap_or(u64::MAX);
        }
        let limit = target.limits().block.smem;
        if bytes > u64::from(limit.get()) {
            return Err(ChainScheduleError::SharedTooLarge { bytes: ByteSize::new(bytes), limit });
        }
        Ok(())
    }
}

/// Fails unless `tree` stages no input in shared memory and holds none in
/// registers. Reindexing tiles, pipelining and tensorizing all need a staged
/// input, which each stage's own validation checks.
fn check_unstaged(stage: ChainStageId, tree: &LoopTree) -> Result<(), ChainScheduleError> {
    // NOTE: TVM lets a stage computed at another's loop stage its inputs
    // and use tensor cores; ptxc's chains start with the row-wise stages
    // layer norm needs, so chain lowering builds only plain loops for now.
    let is_unstaged = tree.caches().is_empty() && tree.local_caches().is_empty();
    if is_unstaged { Ok(()) } else { Err(ChainScheduleError::Staged(stage)) }
}

/// The first loop of `tree`'s nest, up to and including `at`, that threads
/// run or a vector splits.
fn threaded_around(tree: &LoopTree, at: LoopId) -> Option<LoopId> {
    for &id in tree.nest() {
        let threaded = match tree.loops()[id].annotation {
            LoopAnnotation::Bound(axis) => !axis.is_block(),
            LoopAnnotation::Vectorized => true,
            LoopAnnotation::Serial | LoopAnnotation::Unrolled | LoopAnnotation::Pipelined(_) => {
                false
            }
        };
        if threaded {
            return Some(id);
        }
        if id == at {
            return None;
        }
    }
    None
}

/// A block axis a loop of `tree` is bound to, if any.
fn block_axis(tree: &LoopTree) -> Option<ThreadAxis> {
    tree.nest().iter().find_map(|&id| match tree.loops()[id].annotation {
        LoopAnnotation::Bound(axis) if axis.is_block() => Some(axis),
        _ => None,
    })
}
