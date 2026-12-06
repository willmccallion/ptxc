//! Measured records as a training set, split by workload, and how well a
//! model ranks them.

use crate::model::PredictedLatency;
use crate::to_f64;
use ptxc_core::Microseconds;
use ptxc_loop::{LoweredKernel, WorkloadKey};
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroUsize;

/// A kernel for a workload and the latency measured for it.
#[derive(Clone, Debug)]
pub struct MeasuredRecord {
    /// The workload the kernel computes.
    pub workload: WorkloadKey,
    /// The kernel.
    pub kernel: LoweredKernel,
    /// Its measured latency.
    pub latency: Microseconds,
}

/// Records divided by workload, so no held-out workload is trained on.
#[derive(Clone, Debug)]
pub struct WorkloadSplit {
    /// The records to train on.
    pub training: Vec<MeasuredRecord>,
    /// The records of the workloads held out.
    pub held_out: Vec<MeasuredRecord>,
}

impl WorkloadSplit {
    /// `records` split by workload: of their workloads in key order, every
    /// `every`th, from the first, held out.
    pub fn every(records: Vec<MeasuredRecord>, every: NonZeroUsize) -> Self {
        let workloads: BTreeSet<WorkloadKey> =
            records.iter().map(|record| record.workload).collect();
        let held: BTreeSet<WorkloadKey> = workloads.into_iter().step_by(every.get()).collect();
        let (held_out, training) =
            records.into_iter().partition(|record| held.contains(&record.workload));
        Self { training, held_out }
    }
}

/// Kendall's τ-b between `predicted` and `measured`, paired by position.
///
/// 1 where they order every pair alike, -1 where every pair oppositely,
/// ties in either counted as neither. None for fewer than two pairs, or
/// where every value of either is tied.
pub fn kendall_tau(predicted: &[f64], measured: &[f64]) -> Option<f64> {
    let mut counts = PairCounts::default();
    counts.add(predicted, measured);
    counts.tau()
}

/// Kendall's τ-b between `predicted` and `records`' latencies over the
/// pairs of records of one workload only: a model ranks a workload's
/// kernels, and its predictions for two workloads need not compare.
pub fn workload_tau(predicted: &[PredictedLatency], records: &[MeasuredRecord]) -> Option<f64> {
    let mut by_workload: HashMap<WorkloadKey, (Vec<f64>, Vec<f64>)> = HashMap::new();
    for (prediction, record) in predicted.iter().zip(records) {
        let (predictions, latencies) = by_workload.entry(record.workload).or_default();
        predictions.push(prediction.get().get());
        latencies.push(record.latency.get());
    }
    let mut counts = PairCounts::default();
    for (predictions, latencies) in by_workload.values() {
        counts.add(predictions, latencies);
    }
    counts.tau()
}

/// Pairs of predictions and measurements, by how they order.
#[derive(Clone, Copy, Default)]
struct PairCounts {
    concordant: u64,
    discordant: u64,
    tied_predicted: u64,
    tied_measured: u64,
}

impl PairCounts {
    /// Counts the pairs of `predicted` and `measured`, paired by position.
    fn add(&mut self, predicted: &[f64], measured: &[f64]) {
        let pairs: Vec<(f64, f64)> =
            predicted.iter().copied().zip(measured.iter().copied()).collect();
        for (at, &(predicted_here, measured_here)) in pairs.iter().enumerate() {
            for &(predicted_before, measured_before) in &pairs[..at] {
                let predicted_order = predicted_here.total_cmp(&predicted_before);
                let measured_order = measured_here.total_cmp(&measured_before);
                match (predicted_order, measured_order) {
                    (Ordering::Equal, Ordering::Equal) => {}
                    (Ordering::Equal, _) => self.tied_predicted += 1,
                    (_, Ordering::Equal) => self.tied_measured += 1,
                    (predicted, measured) if predicted == measured => self.concordant += 1,
                    _ => self.discordant += 1,
                }
            }
        }
    }

    /// τ-b of the pairs counted, or none where it is undefined.
    fn tau(self) -> Option<f64> {
        let ordered = to_f64(self.concordant + self.discordant);
        let denominator = ((ordered + to_f64(self.tied_predicted))
            * (ordered + to_f64(self.tied_measured)))
        .sqrt();
        (denominator > 0.0)
            .then(|| (to_f64(self.concordant) - to_f64(self.discordant)) / denominator)
    }
}
#[cfg(test)]
mod tests {
    use super::kendall_tau;

    #[test]
    fn tau_is_one_for_the_same_order_and_minus_one_for_the_reverse() {
        let measured = [1.0, 2.0, 3.0, 4.0];

        assert_eq!(kendall_tau(&[10.0, 20.0, 30.0, 40.0], &measured), Some(1.0));
        assert_eq!(kendall_tau(&[4.0, 3.0, 2.0, 1.0], &measured), Some(-1.0));
    }

    #[test]
    fn tau_counts_concordant_less_discordant_pairs_over_the_untied() {
        // Pairs: (1,2) concordant, (1,3) concordant, (2,3) discordant.
        let tau = kendall_tau(&[1.0, 3.0, 2.0], &[1.0, 2.0, 3.0]).unwrap();

        assert!((tau - 1.0 / 3.0).abs() < 1e-12, "{tau}");
    }

    #[test]
    fn ties_shrink_tau_and_all_ties_leave_none() {
        // Pairs: (1,2) concordant, (1,3) concordant, (2,3) tied in the
        // prediction: tau-b = 2 / sqrt(2 * 3).
        let tau = kendall_tau(&[1.0, 2.0, 2.0], &[1.0, 2.0, 3.0]).unwrap();

        assert!((tau - 2.0 / 6.0_f64.sqrt()).abs() < 1e-12, "{tau}");
        assert_eq!(kendall_tau(&[5.0, 5.0], &[1.0, 2.0]), None);
        assert_eq!(kendall_tau(&[1.0], &[1.0]), None);
    }

    #[test]
    fn a_tie_in_the_measurements_alone_shrinks_tau_alike() {
        // Pairs: (1,2) tied in the measurements, (1,3) and (2,3) concordant.
        let tau = kendall_tau(&[1.0, 2.0, 3.0], &[1.0, 1.0, 2.0]).unwrap();

        assert!((tau - 2.0 / 6.0_f64.sqrt()).abs() < 1e-12, "{tau}");
    }

    #[test]
    fn a_pair_tied_in_both_counts_in_neither() {
        assert_eq!(kendall_tau(&[1.0, 1.0, 2.0], &[1.0, 1.0, 2.0]), Some(1.0));
    }
}
