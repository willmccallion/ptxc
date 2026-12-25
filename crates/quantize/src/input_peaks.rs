//! `InputPeaks`: how large each input of a weight matrix gets.

use crate::error::QuantizeError;
use crate::weights::channel_magnitudes;
use ptxc_core::{Axis, HostTensor, TensorData};
use ptxc_graph::ValueName;
use std::collections::HashMap;

/// The largest magnitude each of a weight matrix's inputs takes on
/// calibration data.
#[derive(Clone, PartialEq, Debug)]
pub struct InputPeaks(Vec<f32>);

/// The peaks of each value's inputs, by the value's name.
pub type ValuePeaks = HashMap<ValueName, InputPeaks>;

impl InputPeaks {
    /// The peaks a vector of finite f32, none negative, holds.
    pub fn new(peaks: HostTensor) -> Result<Self, QuantizeError> {
        let is_vector = peaks.shape().rank().get() == 1;
        match peaks.into_parts().1 {
            TensorData::F32(peaks)
                if is_vector && peaks.iter().all(|&peak| peak.is_finite() && peak >= 0.0) =>
            {
                Ok(Self(peaks))
            }
            _ => Err(QuantizeError::Peaks),
        }
    }

    /// The largest magnitude of the `weights` that multiply each input along
    /// `inputs`.
    pub(crate) fn of_weights(weights: &HostTensor, inputs: Axis) -> Result<Self, QuantizeError> {
        Ok(Self(channel_magnitudes(weights, inputs)?))
    }

    /// Counts in the values `more` are the peaks of, which must have as many
    /// inputs.
    pub fn raise(&mut self, more: &Self) -> Result<(), QuantizeError> {
        self.check_as_many(more)?;
        for (peak, more) in self.0.iter_mut().zip(&more.0) {
            *peak = peak.max(*more);
        }
        Ok(())
    }

    /// Fails unless `other` are the peaks of as many inputs.
    pub(crate) const fn check_as_many(&self, other: &Self) -> Result<(), QuantizeError> {
        if self.0.len() == other.0.len() { Ok(()) } else { Err(QuantizeError::Peaks) }
    }

    pub(crate) fn magnitudes(&self) -> &[f32] {
        &self.0
    }
}
