//! Why a stage cannot be computed at a loop of its chain's root, and why a
//! chain's schedule does not run.

use crate::compute::{ChainStageId, TensorName};
use crate::schedule::{LoopId, ScheduleError, ThreadAxis};
use ptxc_core::{ByteSize, Dim};
use ptxc_target::SmemBytes;
use thiserror::Error;

/// Why `compute_at` refuses a stage.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum AttachError {
    /// The root schedule is not of the chain's root stage.
    #[error("the root schedule is not of the chain's last stage")]
    NotRootSchedule,
    /// The root is the stage every other one is computed inside.
    #[error("the root stage cannot be computed at its own loop")]
    Root,
    /// A stage computed at a loop already.
    #[error("stage {0:?} is already computed at a loop")]
    AttachedTwice(ChainStageId),
    /// A stage attached before a stage reading it: readers come first, so
    /// a stage's region is what its readers read.
    #[error("stage {stage:?} is read by stage {reader:?}, which is not computed at a loop yet")]
    ReaderNotAttached {
        /// The stage.
        stage: ChainStageId,
        /// A reader not yet attached.
        reader: ChainStageId,
    },
    /// The loop is not in the root's nest.
    #[error("loop {0:?} is not in the root's nest")]
    NotInNest(LoopId),
    /// A stage at another loop than an attached stage reading it.
    #[error("{0} is computed at another loop than a stage reading it")]
    AtDiffers(TensorName),
    /// Reads of a stage's output at more than one index, or padded, so no
    /// one box holds them.
    #[error("{0} is read at more than one index or padded")]
    Loads(TensorName),
    /// A read through a gather index, whose box depends on data.
    #[error("{0} is read through a gather index")]
    Gathered(TensorName),
    /// A read whose index does not grow affinely with the loops one
    /// iteration of the attach loop runs.
    #[error("{0}'s index does not grow affinely with the loops inside the attach loop")]
    NotAffine(TensorName),
    /// A box reaching past the stage's domain, where its loads are not
    /// proven in bounds.
    #[error("{0}'s region reaches past its domain")]
    Overhangs(TensorName),
    /// A stage no other reads, which has no region.
    #[error("{0} is read by no stage")]
    Unread(TensorName),
    /// Readers reading different boxes.
    #[error("the stages reading {0} read different regions of it")]
    RegionsDiffer(TensorName),
}

/// Why a chain's schedule does not run on a target.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum ChainScheduleError {
    /// A stage's own schedule does not validate.
    #[error("stage {stage:?}: {error}")]
    Stage {
        /// The stage.
        stage: ChainStageId,
        /// Why its schedule does not validate.
        error: ScheduleError,
    },
    /// A root that reduces: a chain's root stores at each point of its
    /// nest, which the stages it reads are computed inside.
    #[error("the chain's root reduces; a root computes each point on its own")]
    RootReduces,
    /// A stage other than the root computed at none of its loops.
    #[error("stage {0:?} is computed at no loop of the root")]
    NotAttached(ChainStageId),
    /// A stage computed inside a loop of the root that threads or a vector
    /// split, where the block's threads do not all run it together.
    #[error(
        "stage {stage:?} is computed inside the root's loop {inside:?}, which is thread-bound or vectorized"
    )]
    InsideThreads {
        /// The stage.
        stage: ChainStageId,
        /// The root's thread-bound or vectorized loop at or around it.
        inside: LoopId,
    },
    /// A stage computed inside a block binding a block axis of its own.
    #[error("stage {stage:?} binds {axis:?}, a block axis, inside the root's block")]
    BlockBound {
        /// The stage.
        stage: ChainStageId,
        /// The block axis.
        axis: ThreadAxis,
    },
    /// A stage running another count of threads along an axis than the
    /// root's block has.
    #[error("stage {stage:?} runs {threads:?} threads on {axis:?}, the root's block {root:?}")]
    Threads {
        /// The stage.
        stage: ChainStageId,
        /// The axis.
        axis: ThreadAxis,
        /// The stage's threads along it.
        threads: Dim,
        /// The root's.
        root: Dim,
    },
    /// A stage whose schedule stages an input in shared memory or holds one
    /// in registers, which a chain's stages do not yet.
    #[error("stage {0:?} stages an input in shared memory or registers")]
    Staged(ChainStageId),
    /// Regions past the shared memory a block has.
    #[error("the stages' regions take {bytes:?} of shared memory; a block has {limit:?}")]
    SharedTooLarge {
        /// The regions' bytes.
        bytes: ByteSize,
        /// The block's shared memory.
        limit: SmemBytes,
    },
}
