//! Least-error calibration: of the thresholds that clip an activation, the
//! one whose int8 grid is nearest its values in squared error, after
//! NVIDIA's `mse` calibrator, ModelOpt's `_compute_amax_mse`.
//!
//! Clipping narrows the grid's steps and so its rounding error, at the cost
//! of the values clipped. Squared error weighs those by how far they are
//! moved, where entropy calibration counts only how many there are.

use crate::calibrator::Calibrator;
use crate::histogram::{BinCount, Histogram};
use crate::threshold::Threshold;

/// ModelOpt's bins of magnitudes.
const BINS: BinCount = BinCount::new(2048);

/// The fewest bins a clip keeps, as ModelOpt's: one for each level a
/// symmetric int8 grid gives a sign.
const FEWEST_BINS: usize = 128;

/// The magnitudes of an activation in 2048 bins over its range.
#[derive(Clone, Debug)]
pub struct LeastError {
    histogram: Histogram,
}

impl LeastError {
    /// A least-error calibrator for an activation whose magnitudes reach
    /// `range`, its min-max threshold.
    pub fn new(range: Threshold) -> Self {
        Self { histogram: Histogram::new(range, BINS) }
    }
}

impl Calibrator for LeastError {
    fn observe(&mut self, values: &[f32]) {
        self.histogram.observe(values);
    }

    /// The clip of least squared error, the larger where two tie, so the
    /// range if nothing was observed.
    // NOTE: ModelOpt tries bins' centres, which stop short of the range;
    // ptxc tries their upper edges, so the range is a candidate and the
    // threshold never errs more than min-max's.
    fn threshold(&self) -> Option<Threshold> {
        (FEWEST_BINS..=BINS.get())
            .rev()
            .map(|clip| self.histogram.edge(clip))
            .map(|threshold| (self.histogram.squared_error(threshold), threshold))
            .min_by(|(error, _), (other, _)| error.total_cmp(other))
            .map(|(_, threshold)| threshold)
    }
}
