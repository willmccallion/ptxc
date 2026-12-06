//! The `CostModel` trait: predict latency and learn from measurements.

use crate::dataset::MeasuredRecord;
use ptxc_core::Microseconds;
use ptxc_loop::LoweredKernel;

/// A latency a cost model predicts: comparable within one model, not
/// necessarily a time the GPU takes.
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
pub struct PredictedLatency(Microseconds);

impl PredictedLatency {
    /// Wraps a prediction.
    pub const fn new(latency: Microseconds) -> Self {
        Self(latency)
    }

    /// The prediction.
    pub const fn get(self) -> Microseconds {
        self.0
    }
}

/// Predicts kernels' latencies, so a search measures only the promising
/// ones, as Ansor's cost model ranks candidates.
pub trait CostModel {
    /// Each of `kernels`' predicted latency, in order.
    fn predict(&self, kernels: &[LoweredKernel]) -> Vec<PredictedLatency>;

    /// Learns from `records`, measured since the last update.
    fn update(&mut self, records: &[MeasuredRecord]);
}
