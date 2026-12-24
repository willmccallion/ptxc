//! Binding host inputs and outputs: each checked against the program's
//! bindings, staged into its own device allocation in its binding's layout,
//! and read back into row-major order (D92).

use crate::error::RuntimeError;
use crate::load::allocation;
use ptxc_core::{HostTensor, TensorData};
use ptxc_cuda::{Context, DeviceBuffer, Stream};
use ptxc_program::{Detached, IoBinding, Program};

/// `inputs` copied to the device on `stream`, after checking each is the
/// type and shape its binding declares.
pub(crate) fn upload(
    context: &Context,
    stream: &Stream,
    program: &Program<Detached>,
    inputs: &[HostTensor],
) -> Result<Vec<DeviceBuffer>, RuntimeError> {
    let mut buffers = input_buffers(context, program)?;
    stage(stream, program, &mut buffers, inputs)?;
    Ok(buffers)
}

/// Copies `inputs` into `buffers`, one per input, on `stream`, after
/// checking each is the type and shape its binding declares.
pub(crate) fn stage(
    stream: &Stream,
    program: &Program<Detached>,
    buffers: &mut [DeviceBuffer],
    inputs: &[HostTensor],
) -> Result<(), RuntimeError> {
    let expected = program.inputs().len();
    if inputs.len() != expected {
        return Err(RuntimeError::InputCount { expected, actual: inputs.len() });
    }
    for ((binding, input), buffer) in program.inputs().iter().zip(inputs).zip(buffers) {
        let dtype = program.buffers()[binding.buffer].dtype;
        if input.dtype() != dtype || input.shape() != &binding.shape {
            let name = binding.name.clone();
            return Err(RuntimeError::Input { name, dtype, shape: binding.shape.clone() });
        }
        let bytes = binding.layout.arrange(input)?.data().to_le_bytes();
        if !bytes.is_empty() {
            stream.copy_from_host(&bytes, buffer)?;
        }
    }
    Ok(())
}

/// A device allocation for each output.
pub(crate) fn output_buffers(
    context: &Context,
    program: &Program<Detached>,
) -> Result<Vec<DeviceBuffer>, RuntimeError> {
    io_buffers(context, program, program.outputs().iter())
}

/// A device allocation for each input.
pub(crate) fn input_buffers(
    context: &Context,
    program: &Program<Detached>,
) -> Result<Vec<DeviceBuffer>, RuntimeError> {
    io_buffers(context, program, program.inputs().iter())
}

/// A device allocation for each of `bindings`, as large as its buffer.
fn io_buffers<'p>(
    context: &Context,
    program: &Program<Detached>,
    bindings: impl Iterator<Item = &'p IoBinding>,
) -> Result<Vec<DeviceBuffer>, RuntimeError> {
    bindings
        .map(|binding| {
            let buffer = program.buffers()[binding.buffer];
            let size =
                buffer.elements.in_bytes(buffer.dtype).map_err(|_| RuntimeError::TooLarge)?;
            allocation(context, size)
        })
        .collect()
}

/// Each output read back on `stream`, after the work queued on it, with its
/// binding's shape.
pub(crate) fn download(
    stream: &Stream,
    program: &Program<Detached>,
    outputs: &[DeviceBuffer],
) -> Result<Vec<HostTensor>, RuntimeError> {
    program
        .outputs()
        .iter()
        .zip(outputs)
        .map(|(binding, device)| {
            let buffer = program.buffers()[binding.buffer];
            let size =
                buffer.elements.in_bytes(buffer.dtype).map_err(|_| RuntimeError::TooLarge)?;
            let mut bytes =
                vec![0_u8; usize::try_from(size.get()).map_err(|_| RuntimeError::TooLarge)?];
            if !bytes.is_empty() {
                stream.copy_to_host(device, &mut bytes)?;
            }
            let data = TensorData::from_le_bytes(buffer.dtype, buffer.elements, &bytes)?;
            Ok(binding.layout.restore(data, &binding.shape)?)
        })
        .collect()
}
