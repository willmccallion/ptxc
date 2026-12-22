//! Tuning tasks: the distinct workloads of a model's kernels, as Ansor
//! extracts them, each weighted by how often the model runs it.

use ptxc_loop::WorkloadKey;
use ptxc_schedule::Workload;

/// A workload to tune and how many of a model's kernels compute it.
#[derive(Clone, Debug)]
pub struct Task {
    /// The workload's key.
    pub key: WorkloadKey,
    /// The workload, as its first kernel computes it.
    pub workload: Workload,
    /// The kernels that compute it: what a second its kernel saves saves
    /// the model this many times over.
    pub occurrences: u32,
}

/// The tasks of `workloads`, in the order they first appear.
pub fn tasks(workloads: impl IntoIterator<Item = Workload>) -> Vec<Task> {
    let mut found: Vec<Task> = Vec::new();
    for workload in workloads {
        let key = workload.key();
        match found.iter_mut().find(|task| task.key == key) {
            Some(task) => task.occurrences += 1,
            None => found.push(Task { key, workload, occurrences: 1 }),
        }
    }
    found
}
