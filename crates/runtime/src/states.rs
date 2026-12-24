//! The tensors a program keeps between runs: allocated as zeros, or shared
//! with a program loaded before it.

use crate::error::RuntimeError;
use crate::load::{LoadedProgram, allocation};
use ptxc_core::{ByteSize, IndexVec};
use ptxc_cuda::{Context, DeviceBuffer};
use ptxc_program::{IoBinding, Program, StateIndex};
use std::sync::Arc;

/// A new tensor of zeros for each of `program`'s states.
pub(crate) fn zeroed(
    program: &Program,
    context: &Context,
) -> Result<IndexVec<StateIndex, Arc<DeviceBuffer>>, RuntimeError> {
    program.states().iter().map(|state| zeros(program, state, context).map(Arc::new)).collect()
}

/// `running`'s tensor for each of `program`'s states.
pub(crate) fn shared(
    program: &Program,
    running: &LoadedProgram,
) -> Result<IndexVec<StateIndex, Arc<DeviceBuffer>>, RuntimeError> {
    program
        .states()
        .iter()
        .map(|state| {
            let kept = running.program.states().iter_enumerated();
            let same = kept.into_iter().find(|(_, kept)| {
                let dtype =
                    |program: &Program, state: &IoBinding| program.buffers()[state.buffer].dtype;
                (&kept.name, &kept.shape, kept.layout) == (&state.name, &state.shape, state.layout)
                    && dtype(&running.program, kept) == dtype(program, state)
            });
            let (index, _) = same.ok_or_else(|| RuntimeError::State(state.name.clone()))?;
            Ok(Arc::clone(&running.states[index]))
        })
        .collect()
}

fn zeros(
    program: &Program,
    state: &IoBinding,
    context: &Context,
) -> Result<DeviceBuffer, RuntimeError> {
    let buffer = program.buffers()[state.buffer];
    let size = buffer.elements.in_bytes(buffer.dtype).map_err(|_| RuntimeError::TooLarge)?;
    let mut kept = allocation(context, size)?;
    context.stream()?.copy_from_host(&vec![0; host_size(kept.size())?], &mut kept)?;
    Ok(kept)
}

fn host_size(size: ByteSize) -> Result<usize, RuntimeError> {
    usize::try_from(size.get()).map_err(|_| RuntimeError::TooLarge)
}
