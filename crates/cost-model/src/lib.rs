//! Cost models that predict kernel latency from loop IR features.

mod dataset;
mod features;
mod learned;
mod model;
mod roofline;
mod traffic;

pub use dataset::{MeasuredRecord, kendall_tau};
pub use features::KernelFeatures;
pub use model::{CostModel, PredictedLatency};
pub use roofline::{DeviceRates, Roofline};

/// `count` as a float; counts here are far below 2^53, where `f64` starts
/// to lose integers.
#[allow(clippy::cast_precision_loss, reason = "counts below 2^53 convert exactly")]
const fn to_f64(count: u64) -> f64 {
    count as f64
}
