//! Min-max calibration, as ONNX Runtime's `MinMaxCalibrater` with
//! symmetric activations: the threshold is the largest magnitude seen.

use crate::calibrator::Calibrator;
use crate::threshold::Threshold;

/// The largest magnitude among every value observed. NaNs are skipped, as
/// NumPy's `nanmax` skips them.
#[derive(Clone, Copy, Debug, Default)]
pub struct MinMax {
    largest: f32,
}

impl Calibrator for MinMax {
    fn observe(&mut self, values: &[f32]) {
        self.largest = values.iter().fold(self.largest, |largest, value| largest.max(value.abs()));
    }

    fn threshold(&self) -> Option<Threshold> {
        Threshold::new(self.largest)
    }
}
