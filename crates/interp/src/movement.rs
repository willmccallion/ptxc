//! Ops that only move data, written once for every element type: each
//! output element is a source element at a computed position.

use crate::error::{InterpError, Malformed};
use ptxc_core::{TensorData, with_tensor_data};

/// The elements at `positions`, in order.
pub(crate) fn take(data: &TensorData, positions: &[usize]) -> TensorData {
    with_tensor_data!(data, elements => {
        TensorData::from(positions.iter().map(|&position| elements[position]).collect::<Vec<_>>())
    })
}

/// Several tensors' elements end to end, so positions can index any of them.
pub(crate) fn join(parts: &[&TensorData]) -> Result<TensorData, InterpError> {
    let Some((first, rest)) = parts.split_first() else {
        return Ok(TensorData::from(Vec::<f32>::new()));
    };
    let mut joined = (*first).clone();
    for part in rest {
        append(&mut joined, part)?;
    }
    Ok(joined)
}

fn append(joined: &mut TensorData, part: &TensorData) -> Result<(), InterpError> {
    macro_rules! extend {
        ($($variant:ident),+) => {
            match (joined, part) {
                $((TensorData::$variant(into), TensorData::$variant(from)) => into.extend_from_slice(from),)+
                (_, other) => return Err(Malformed::DType(other.dtype()).into()),
            }
        };
    }
    extend!(F32, F16, Bf16, F8E4M3Fn, F8E5M2, I4, I8, U8, I32, I64, Bool);
    Ok(())
}
