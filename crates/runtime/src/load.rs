//! Loads a `Program`: its modules, the arena of intermediates, its
//! constants and the tensors it keeps between runs, once.

use crate::constants::Constants;
use crate::error::RuntimeError;
use crate::states;
use ptxc_core::{ByteSize, IndexVec};
use ptxc_cuda::{Context, Device, DeviceBuffer, Function};
use ptxc_program::{KernelId, Program, StateIndex};
use std::sync::Arc;

/// A program on a device, ready to run.
#[derive(Debug)]
pub struct LoadedProgram {
    pub(crate) program: Program,
    pub(crate) context: Context,
    pub(crate) functions: IndexVec<KernelId, Function>,
    pub(crate) arena: DeviceBuffer,
    pub(crate) constants: Constants,
    pub(crate) states: IndexVec<StateIndex, Arc<DeviceBuffer>>,
}

impl LoadedProgram {
    /// `program` loaded onto the same device, keeping the same tensors
    /// between runs: each of its states is this program's of the same name,
    /// so one reads what the other wrote, as a model's prompt and one-token
    /// programs share its caches. A constant this program holds too, such as
    /// a weight, is not uploaded again.
    ///
    /// Neither orders its work against the other's: a run that reads what
    /// another program wrote must be queued on that run's stream, or after
    /// it has finished.
    pub fn load_beside(&self, program: Program) -> Result<Self, RuntimeError> {
        let states = states::shared(&program, self)?;
        let held = (&self.program, &self.constants);
        let constants = Constants::share(&program, held, &self.context)?;
        with_tensors(program, self.context.clone(), (constants, states))
    }

    /// The bytes of constants uploaded for this program, those it shares
    /// with one loaded before it left out.
    pub const fn uploaded_constants(&self) -> ByteSize {
        self.constants.uploaded()
    }
}

/// `program` loaded onto `device`, whose compute capability must be the
/// program's target.
pub fn load(program: Program, device: &Device) -> Result<LoadedProgram, RuntimeError> {
    let capability = device.compute_capability()?;
    let target = program.target();
    if (capability.major, capability.minor) != (target.major(), target.minor()) {
        return Err(RuntimeError::Target { program: target, device: capability });
    }
    let context = device.primary_context();
    let states = states::zeroed(&program, &context)?;
    let constants = Constants::upload(&program, &context)?;
    with_tensors(program, context, (constants, states))
}

/// `program` loaded into `context`, reading `constants` and keeping
/// `states`.
fn with_tensors(
    program: Program,
    context: Context,
    (constants, states): (Constants, IndexVec<StateIndex, Arc<DeviceBuffer>>),
) -> Result<LoadedProgram, RuntimeError> {
    let functions = program
        .kernels()
        .iter()
        .map(|kernel| context.load_ptx(&kernel.ptx)?.function(&kernel.name))
        .collect::<Result<_, _>>()?;
    let arena = allocation(&context, program.arena())?;
    Ok(LoadedProgram { program, context, functions, arena, constants, states })
}

/// A device allocation of `size` bytes.
// NOTE: the driver refuses zero-byte allocations, so an empty arena or blob
// takes one byte nothing reads.
pub(crate) fn allocation(context: &Context, size: ByteSize) -> Result<DeviceBuffer, RuntimeError> {
    Ok(context.alloc(ByteSize::new(size.get().max(1)))?)
}

/// `length` host bytes as a device size.
pub(crate) fn byte_size(length: usize) -> Result<ByteSize, RuntimeError> {
    u64::try_from(length).map(ByteSize::new).map_err(|_| RuntimeError::TooLarge)
}
