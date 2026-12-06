//! Scores candidates by cost model alone, for GPU-free tests.

use super::measurer::{Candidate, MeasureError, Measurer};
use ptxc_core::Microseconds;
use ptxc_cost_model::CostModel;
use ptxc_loop::LoweredKernel;

/// A measurer that takes a cost model's prediction as the measurement, so
/// the tuner runs without a GPU.
#[derive(Debug)]
pub struct ModelOnly<M> {
    model: M,
}

impl<M: CostModel> ModelOnly<M> {
    /// The measurer `model` predicts for.
    pub const fn new(model: M) -> Self {
        Self { model }
    }
}

impl<M: CostModel> Measurer for ModelOnly<M> {
    fn measure(&mut self, candidates: &[Candidate]) -> Vec<Result<Microseconds, MeasureError>> {
        let kernels: Vec<LoweredKernel> =
            candidates.iter().map(|candidate| candidate.kernel.clone()).collect();
        self.model.predict(&kernels).into_iter().map(|latency| Ok(latency.get())).collect()
    }
}
