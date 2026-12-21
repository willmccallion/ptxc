//! Why a stage cannot be computed at a loop of its chain's root.

use crate::compute::{ChainStageId, TensorName};
use crate::schedule::LoopId;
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
