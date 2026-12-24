//! The compiled model: kernels, launch configuration, buffer plan and
//! execution steps, independent of any IR, and its file format.

mod buffer_plan;
mod dependencies;
mod format;
mod kernel;
mod program;
mod step;

pub use buffer_plan::{
    BUFFER_ALIGNMENT, Buffer, BufferId, InputIndex, Location, OutputIndex, StateIndex,
};
pub use dependencies::{StepIndex, dependencies};
pub use format::{FORMAT_VERSION, FormatError, load, save};
pub use kernel::{KernelId, KernelSpec, LaunchConfig, ParamAccess};
pub use program::{Detached, IoBinding, Program, ProgramError, ProgramParts};
pub use step::Step;
