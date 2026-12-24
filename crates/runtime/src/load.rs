//! Loads a `Program`: its modules, the arena of intermediates, its
//! constants and the tensors it keeps between runs, once.

use crate::constants::Constants;
use crate::error::RuntimeError;
use crate::states::{self, States};
use ptxc_core::{ByteSize, IndexVec};
use ptxc_cuda::{Context, Device, DeviceBuffer, Function};
use ptxc_program::{Detached, KernelId, Program};
use ptxc_target::SmVersion;
use std::iter;

/// A program on a device, ready to run. Its constants are there alone: a
/// model's weights take no host memory once it is loaded.
#[derive(Debug)]
pub struct LoadedProgram {
    pub(crate) program: Program<Detached>,
    pub(crate) context: Context,
    pub(crate) functions: IndexVec<KernelId, Function>,
    pub(crate) arena: DeviceBuffer,
    pub(crate) constants: Constants,
    pub(crate) states: States,
}

impl LoadedProgram {
    /// The bytes of constants uploaded for this program, those it shares
    /// with the first it was loaded together with left out.
    pub const fn uploaded_constants(&self) -> ByteSize {
        self.constants.uploaded()
    }
}

/// `program` loaded onto `device`, whose compute capability must be the
/// program's target.
pub fn load(program: Program, device: &Device) -> Result<LoadedProgram, RuntimeError> {
    check_target(program.target(), device)?;
    let context = device.primary_context();
    let tensors = Tensors::new(&program, &context)?;
    assemble(program, context, tensors)
}

/// `programs` loaded onto `device`, all keeping the same tensors between
/// runs.
///
/// Each state is the first program's of the same name, so one reads what
/// another wrote, as a model's prompt and one-token programs share its
/// caches. A constant the first holds too, such as a weight, is uploaded
/// once.
///
/// None orders its work against another's: a run that reads what another
/// program wrote must be queued on that run's stream, or after it has
/// finished.
pub fn load_together(
    programs: Vec<Program>,
    device: &Device,
) -> Result<Vec<LoadedProgram>, RuntimeError> {
    let Some((first, others)) = programs.split_first() else { return Ok(Vec::new()) };
    programs.iter().try_for_each(|program| check_target(program.target(), device))?;
    let context = device.primary_context();
    let held = Tensors::new(first, &context)?;
    let shared = others
        .iter()
        .map(|program| Tensors::shared(program, (first, &held), &context))
        .collect::<Result<Vec<_>, _>>()?;
    programs
        .into_iter()
        .zip(iter::once(held).chain(shared))
        .map(|(program, tensors)| assemble(program, context.clone(), tensors))
        .collect()
}

fn check_target(target: SmVersion, device: &Device) -> Result<(), RuntimeError> {
    let capability = device.compute_capability()?;
    if (capability.major, capability.minor) != (target.major(), target.minor()) {
        return Err(RuntimeError::Target { program: target, device: capability });
    }
    Ok(())
}

/// The tensors a program finds on the device each time it runs.
struct Tensors {
    constants: Constants,
    states: States,
}

impl Tensors {
    /// `program`'s own.
    fn new(program: &Program, context: &Context) -> Result<Self, RuntimeError> {
        let states = states::zeroed(program, context)?;
        Ok(Self { constants: Constants::upload(program, context)?, states })
    }

    /// `program`'s, those `first` has too being the ones it `held`.
    fn shared(
        program: &Program,
        (first, held): (&Program, &Self),
        context: &Context,
    ) -> Result<Self, RuntimeError> {
        let states = states::shared(program, (first, &held.states))?;
        let constants = Constants::share(program, (first, &held.constants), context)?;
        Ok(Self { constants, states })
    }
}

/// `program` loaded into `context` with its `tensors`, its host copy of the
/// constants freed.
fn assemble(
    program: Program,
    context: Context,
    Tensors { constants, states }: Tensors,
) -> Result<LoadedProgram, RuntimeError> {
    let program = program.detach();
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
