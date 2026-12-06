//! A model trained on measured records, as Ansor's `XGBoost` model is:
//! gradient-boosted trees over a kernel's features, predicting its
//! throughput relative to the fastest kernel measured for its workload.

mod boosting;
mod tree;

pub use boosting::Boosting;
pub use tree::TreeShape;

use crate::dataset::MeasuredRecord;
use crate::features::KernelFeatures;
use crate::model::{CostModel, PredictedLatency};
use boosting::Ensemble;
use ptxc_core::Microseconds;
use ptxc_loop::{LoweredKernel, WorkloadKey};
use ptxc_target::Limits;
use std::collections::HashMap;

/// The least relative throughput a prediction is taken as, so that its
/// inverse, the relative latency, stays finite and ordered.
const LEAST_THROUGHPUT: f64 = 1e-3;

/// Gradient-boosted trees trained on every record measured so far.
#[derive(Clone, Debug)]
pub struct LearnedModel {
    limits: Limits,
    boosting: Boosting,
    measured: Vec<Measured>,
    ensemble: Option<Ensemble>,
}

/// A measured record as the model trains on it.
#[derive(Clone, Debug)]
struct Measured {
    workload: WorkloadKey,
    features: Vec<f64>,
    latency: Microseconds,
}

impl LearnedModel {
    /// An untrained model of kernels on a target with `limits`, trained as
    /// `boosting` says.
    pub const fn new(limits: Limits, boosting: Boosting) -> Self {
        Self { limits, boosting, measured: Vec::new(), ensemble: None }
    }

    /// Whether the model has trained on any record.
    pub const fn is_trained(&self) -> bool {
        self.ensemble.is_some()
    }

    /// `kernel`'s features as the trees read them: each count on a log
    /// scale, as Ansor's are, so a split divides by ratios.
    fn features(&self, kernel: &LoweredKernel) -> Vec<f64> {
        let features = KernelFeatures::of(kernel, &self.limits).to_vec();
        features.into_iter().map(f64::ln_1p).collect()
    }
}

impl CostModel for LearnedModel {
    /// Each kernel's latency relative to its workload's fastest: 1 at the
    /// fastest, larger for slower. Untrained, every kernel predicts 1.
    fn predict(&self, kernels: &[LoweredKernel]) -> Vec<PredictedLatency> {
        kernels
            .iter()
            .map(|kernel| {
                let throughput = self
                    .ensemble
                    .as_ref()
                    .map_or(1.0, |ensemble| ensemble.predict(&self.features(kernel)));
                let latency = 1.0 / throughput.max(LEAST_THROUGHPUT);
                PredictedLatency::new(Microseconds::new(latency))
            })
            .collect()
    }

    /// Adds `records` to those trained on and retrains on them all.
    fn update(&mut self, records: &[MeasuredRecord]) {
        let added = records.iter().map(|record| Measured {
            workload: record.workload,
            features: self.features(&record.kernel),
            latency: record.latency,
        });
        let added: Vec<Measured> = added.collect();
        self.measured.extend(added);
        let rows: Vec<Vec<f64>> =
            self.measured.iter().map(|measured| measured.features.clone()).collect();
        let targets = relative_throughputs(&self.measured);
        self.ensemble = Some(Ensemble::fit(&rows, &targets, self.boosting));
    }
}

/// Each record's throughput relative to the fastest of its workload: 1 for
/// that one, toward 0 for slower ones, so workloads of any size train
/// alike, as Ansor normalises its labels.
fn relative_throughputs(measured: &[Measured]) -> Vec<f64> {
    let mut fastest: HashMap<WorkloadKey, f64> = HashMap::new();
    for record in measured {
        let best = fastest.entry(record.workload).or_insert(f64::INFINITY);
        *best = best.min(record.latency.get());
    }
    measured.iter().map(|record| fastest[&record.workload] / record.latency.get()).collect()
}

#[cfg(test)]
mod tests {
    use super::{Measured, relative_throughputs};
    use ptxc_core::Microseconds;
    use ptxc_loop::WorkloadKey;

    fn measured(workload: &str, latency: f64) -> Measured {
        let workload: WorkloadKey = workload.parse().unwrap();
        Measured { workload, features: Vec::new(), latency: Microseconds::new(latency) }
    }

    #[test]
    fn throughput_is_relative_to_the_fastest_of_the_same_workload() {
        let records =
            [measured("a", 2.0), measured("b", 30.0), measured("a", 8.0), measured("b", 10.0)];

        assert_eq!(relative_throughputs(&records), [1.0, 1.0 / 3.0, 0.25, 1.0]);
    }
}
