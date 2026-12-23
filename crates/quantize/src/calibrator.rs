//! The `Calibrator` trait: what an activation's observed values say its
//! quantization threshold should be, as ONNX Runtime's `CalibraterBase`
//! and TensorRT's `IInt8Calibrator` decide it.

use crate::threshold::Threshold;

/// Gathers one activation's values over the calibration batches and picks
/// the threshold its symmetric grid clips to.
pub trait Calibrator {
    /// Folds in one batch's values of the activation.
    fn observe(&mut self, values: &[f32]);

    /// The threshold the values seen so far call for, or `None` if they
    /// were not all finite or NaN.
    fn threshold(&self) -> Option<Threshold>;
}
