//! Records split by workload, and τ over the pairs within a workload.

use crate::{add, lowered};
use ptxc_core::Microseconds;
use ptxc_cost_model::{MeasuredRecord, PredictedLatency, WorkloadSplit, workload_tau};
use ptxc_loop::WorkloadKey;
use std::num::NonZeroUsize;

/// A record of workload `key`, its kernel immaterial, measured at `latency`.
fn record(key: &str, latency: f64) -> MeasuredRecord {
    MeasuredRecord {
        workload: key.parse().unwrap(),
        kernel: lowered(&add(64)),
        latency: Microseconds::new(latency),
    }
}

fn predicted(latencies: &[f64]) -> Vec<PredictedLatency> {
    latencies.iter().map(|&latency| PredictedLatency::new(Microseconds::new(latency))).collect()
}

#[test]
fn every_nth_workload_in_key_order_is_held_out_whole() {
    let records = ["c", "a", "b", "a", "d", "c"].map(|key| record(key, 1.0)).to_vec();

    let split = WorkloadSplit::every(records, NonZeroUsize::new(2).unwrap());

    let keys = |records: &[MeasuredRecord]| -> Vec<WorkloadKey> {
        records.iter().map(|record| record.workload).collect()
    };
    let key = |text: &str| text.parse::<WorkloadKey>().unwrap();
    assert_eq!(keys(&split.held_out), [key("c"), key("a"), key("a"), key("c")]);
    assert_eq!(keys(&split.training), [key("b"), key("d")]);
}

#[test]
fn tau_within_workloads_ignores_pairs_across_them() {
    // Within each workload the prediction orders both kernels rightly;
    // across them it would not, as workload b is predicted faster.
    let records = [record("a", 1.0), record("a", 2.0), record("b", 10.0), record("b", 20.0)];

    let tau = workload_tau(&predicted(&[5.0, 6.0, 1.0, 2.0]), &records);

    assert_eq!(tau, Some(1.0));
}

#[test]
fn tau_within_workloads_pools_their_pairs() {
    // a's pair ordered rightly, b's wrongly: one concordant, one discordant.
    let records = [record("a", 1.0), record("a", 2.0), record("b", 10.0), record("b", 20.0)];

    let tau = workload_tau(&predicted(&[1.0, 2.0, 2.0, 1.0]), &records);

    assert_eq!(tau, Some(0.0));
}
