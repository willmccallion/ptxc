//! The `Measurer` trait: what a candidate is and why its measurement can
//! fail.

use ptxc_codegen::CodegenError;
use ptxc_core::{BytesError, Microseconds, SizeError};
use ptxc_cuda::CudaError;
use ptxc_loop::{ComputeDef, LoweredKernel};
use ptxc_schedule::RuleError;
use ptxc_testkit::compare::OutputsMismatch;
use std::sync::Arc;
use thiserror::Error;

/// A kernel proposed for a workload.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// The workload: the definition the kernel must compute.
    pub workload: Arc<ComputeDef>,
    /// The kernel, under a schedule the search chose.
    pub kernel: LoweredKernel,
}

/// Why a candidate has no measurement.
#[derive(Debug, Error)]
pub enum MeasureError {
    /// The kernel did not generate.
    #[error(transparent)]
    Codegen(#[from] CodegenError),
    /// The device refused the kernel, its launch or its buffers.
    #[error(transparent)]
    Device(#[from] CudaError),
    /// An output's bytes do not read as its type.
    #[error(transparent)]
    Bytes(#[from] BytesError),
    /// A buffer's size in bytes passes 2^64.
    #[error(transparent)]
    Size(#[from] SizeError),
    /// A buffer is larger than the host can address.
    #[error("a buffer is larger than this host can address")]
    TooLarge,
    /// The workload's default schedule, its reference, did not apply.
    #[error(transparent)]
    Reference(#[from] RuleError),
    /// A model predicts the kernel cannot run: no SM holds one of its
    /// blocks.
    #[error("the kernel cannot run: no SM holds one of its blocks")]
    DoesNotFit,
    /// The kernel's outputs differ from its workload's reference.
    #[error("the candidate computes a different result: {0}")]
    Wrong(#[from] OutputsMismatch),
}

/// Measures candidates' latencies.
pub trait Measurer {
    /// Each of `candidates`' latency, or why it has none, in order.
    fn measure(&mut self, candidates: &[Candidate]) -> Vec<Result<Microseconds, MeasureError>>;
}
