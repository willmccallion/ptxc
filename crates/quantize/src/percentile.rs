//! Percentile calibration, as ONNX Runtime's `PercentileCalibrater` with
//! symmetric activations: the threshold is the magnitude below which
//! 99.999% of the values lie, so rare outliers clip and the rest get finer
//! steps.

use crate::calibrator::Calibrator;
use crate::histogram::{BinCount, Histogram};
use crate::threshold::Threshold;
use ptxc_core::convert::count_to_f64;

/// ONNX Runtime's default share of magnitudes kept below the threshold.
const KEPT: f64 = 0.99999;

/// ONNX Runtime's default bins for percentile calibration.
const BINS: BinCount = BinCount::new(2048);

/// The magnitudes of an activation in 2048 bins over its range.
#[derive(Clone, Debug)]
pub struct Percentile {
    histogram: Histogram,
}

impl Percentile {
    /// A percentile calibrator for an activation whose magnitudes reach
    /// `range`, its min-max threshold.
    ///
    // NOTE: ONNX Runtime gathers every batch's values and bins them between
    // their smallest and largest magnitudes; ptxc takes the range from a
    // min-max pass and bins each batch over `[0, range]`, as TensorRT's
    // histogram calibrator does, so it holds one batch at a time. The edges
    // agree wherever an activation takes zero, as nearly all do.
    pub fn new(range: Threshold) -> Self {
        Self { histogram: Histogram::new(range, BINS) }
    }
}

impl Calibrator for Percentile {
    fn observe(&mut self, values: &[f32]) {
        self.histogram.observe(values);
    }

    /// The lower edge of the first bin at which the cumulative share of
    /// magnitudes reaches 99.999%, as NumPy's `searchsorted` finds it.
    fn threshold(&self) -> Option<Threshold> {
        let counts = self.histogram.counts();
        let total = count_to_f64(counts.iter().sum());
        let mut seen = 0;
        let bin = counts.iter().position(|&count| {
            seen += count;
            count_to_f64(seen) / total >= KEPT
        });
        Some(self.histogram.edge(bin.unwrap_or(0)))
    }
}
