//! Tuning tasks: the distinct workloads of a model's stages, as Ansor
//! extracts them, each weighted by how often the model runs it.

use ptxc_loop::{ComputeDef, WorkloadKey};
use std::sync::Arc;

/// A workload to tune and how many of a model's stages compute it.
#[derive(Clone, Debug)]
pub struct Task {
    /// The workload's key.
    pub key: WorkloadKey,
    /// The workload, as its first stage defines it.
    pub workload: Arc<ComputeDef>,
    /// The stages that compute it: what a second its kernel saves saves the
    /// model this many times over.
    pub occurrences: u32,
}

/// The tasks of `stages`, in the order their workloads first appear.
pub fn tasks<'s>(stages: impl IntoIterator<Item = &'s Arc<ComputeDef>>) -> Vec<Task> {
    let mut found: Vec<Task> = Vec::new();
    for stage in stages {
        let key = WorkloadKey::of(stage);
        match found.iter_mut().find(|task| task.key == key) {
            Some(task) => task.occurrences += 1,
            None => found.push(Task { key, workload: Arc::clone(stage), occurrences: 1 }),
        }
    }
    found
}
