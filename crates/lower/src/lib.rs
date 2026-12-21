//! Lowering from graph IR fused groups to loop IR compute definitions.

mod builder;
mod chain;
mod compose;
mod error;
mod fuse;
mod group;
mod ops;
mod precision;
mod stage;

pub use chain::{GroupKernel, KernelBindings, StageChain};
pub use error::LowerError;
pub use group::lower;
pub use stage::{Binding, IntermediateId, LoweredGroup, Stage, TableId, View};
