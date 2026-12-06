//! How well each cost model ranks a model's tuning records: Kendall's τ
//! over pairs of one workload's kernels, on workloads the learned model
//! was not trained on.

use crate::task::Task;
use ptxc_cost_model::{
    Boosting, CostModel, DeviceRates, LearnedModel, MeasuredRecord, Roofline, WorkloadSplit,
    workload_tau,
};
use ptxc_loop::LoweredKernel;
use ptxc_schedule::{StaleRecord, TuningRecord};
use ptxc_target::Target;
use std::num::NonZeroUsize;

/// The cost models' τ on the held-out records.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ranking {
    /// The records trained on.
    pub trained: usize,
    /// The records held out, of whole workloads.
    pub held_out: usize,
    /// The learned model's τ on them, trained on the rest.
    pub learned: Option<f64>,
    /// The roofline's τ on them.
    pub roofline: Option<f64>,
}

/// The cost models' ranking of `records` of `tasks` on `target`, of
/// whose workloads every `every`th is held out; and the records that no
/// longer replay.
pub fn ranking(
    tasks: &[Task],
    records: &[TuningRecord],
    (target, rates): (Target, DeviceRates),
    every: NonZeroUsize,
) -> (Ranking, Vec<StaleRecord>) {
    let (measured, stale) = replayed(tasks, records, &target);
    let split = WorkloadSplit::every(measured, every);
    let mut learned = LearnedModel::new(*target.limits(), Boosting::DEFAULT);
    learned.update(&split.training);
    let roofline = Roofline::new(rates, *target.limits());
    let kernels: Vec<LoweredKernel> =
        split.held_out.iter().map(|record| record.kernel.clone()).collect();
    let tau = |model: &dyn CostModel| workload_tau(&model.predict(&kernels), &split.held_out);
    let ranking = Ranking {
        trained: split.training.len(),
        held_out: split.held_out.len(),
        learned: tau(&learned),
        roofline: tau(&roofline),
    };
    (ranking, stale)
}

/// `records` of `tasks` on `target` replayed to their kernels, and those
/// that no longer replay; records of other workloads or targets are left
/// out.
fn replayed(
    tasks: &[Task],
    records: &[TuningRecord],
    target: &Target,
) -> (Vec<MeasuredRecord>, Vec<StaleRecord>) {
    let mut measured = Vec::new();
    let mut stale = Vec::new();
    for record in records.iter().filter(|record| record.target == target.sm()) {
        let Some(task) = tasks.iter().find(|task| task.key == record.key) else { continue };
        match record.replay(&task.workload, target) {
            Ok(schedule) => measured.push(MeasuredRecord {
                workload: record.key,
                kernel: schedule.lower(),
                latency: record.latency,
            }),
            Err(error) => stale.push(error),
        }
    }
    (measured, stale)
}
