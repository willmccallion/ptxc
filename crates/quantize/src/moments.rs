//! `InputMoments`: the inputs a weight matrix multiplies, summed up as GPTQ
//! sums them.

use crate::error::QuantizeError;
use ptxc_core::{Dim, HostTensor, TensorData};

/// `xᵀx` summed over the inputs `x`, a row each, that calibration data gives
/// a weight matrix: GPTQ's Hessian, up to a constant factor.
///
/// Rounding a column of weights by `e` moves its outputs by `eᵀ xᵀx e`,
/// squared and summed.
#[derive(Clone, PartialEq, Debug)]
pub struct InputMoments {
    inputs: Dim,
    /// `[inputs, inputs]`, row-major.
    sums: Vec<f32>,
}

impl InputMoments {
    /// The moments of `inputs` inputs before any values are seen.
    pub fn none(inputs: Dim) -> Result<Self, QuantizeError> {
        let count = usize::try_from(inputs.get()).ok().and_then(|inputs| inputs.checked_pow(2));
        Ok(Self { inputs, sums: vec![0.0; count.ok_or(QuantizeError::TooLarge)?] })
    }

    /// The moments a square matrix of finite f32 holds.
    pub fn new(sums: HostTensor) -> Result<Self, QuantizeError> {
        let (shape, values) = sums.into_parts();
        match (shape.dims(), values) {
            ([rows, columns], TensorData::F32(sums))
                if rows == columns && sums.iter().all(|sum| sum.is_finite()) =>
            {
                Ok(Self { inputs: *rows, sums })
            }
            _ => Err(QuantizeError::Moments),
        }
    }

    /// Counts in the inputs `more` sums, which must be as wide.
    pub fn add(&mut self, more: &Self) -> Result<(), QuantizeError> {
        if self.inputs != more.inputs {
            return Err(QuantizeError::InputCount { moments: more.inputs, inputs: self.inputs });
        }
        for (sum, more) in self.sums.iter_mut().zip(&more.sums) {
            *sum += more;
        }
        Ok(())
    }

    /// How many inputs the weight matrix has.
    pub(crate) const fn inputs(&self) -> Dim {
        self.inputs
    }

    /// The sums, `[inputs, inputs]` and row-major.
    pub(crate) fn sums(&self) -> &[f32] {
        &self.sums
    }
}
