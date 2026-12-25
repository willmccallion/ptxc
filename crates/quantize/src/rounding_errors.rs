//! `RoundingErrors`: how much int8 loses of a value that weight matrices
//! multiply.

use crate::error::QuantizeError;
use ptxc_core::{HostTensor, TensorData};

/// The most that int8 may lose of a value for its products to read it so, as
/// the mean of its rows' errors (D183).
const MOST_LOST: f64 = 0.0015;

/// Each row's squared error on an [`InputGrid`](crate::InputGrid), over the
/// row's own length squared: the inverse of the signal-to-noise ratio ONNX
/// Runtime's quantization debugger reports for a whole tensor.
// NOTE: that debugger weighs rows by their size. A language model's first
// token can be a thousand times larger than the rest, and would alone decide
// whether int8 holds them, so each row counts alike here.
#[derive(Clone, PartialEq, Debug)]
pub struct RoundingErrors(Vec<f32>);

impl RoundingErrors {
    /// The errors a vector of finite f32 holds.
    pub fn new(errors: HostTensor) -> Result<Self, QuantizeError> {
        match errors.into_parts().1 {
            TensorData::F32(errors) if errors.iter().all(|error| error.is_finite()) => {
                Ok(Self(errors))
            }
            _ => Err(QuantizeError::RoundingErrors),
        }
    }

    /// Counts in the rows `more` are the errors of.
    pub fn extend(&mut self, more: &Self) -> Result<(), QuantizeError> {
        self.0.extend(&more.0);
        Ok(())
    }

    /// Whether int8 holds the value well enough for the products reading it.
    pub fn are_tolerable(&self) -> bool {
        self.0.iter().map(|&error| f64::from(error) - MOST_LOST).sum::<f64>() <= 0.0
    }
}
