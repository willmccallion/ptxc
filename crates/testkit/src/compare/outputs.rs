//! Comparison of a program's outputs with their references, output by
//! output.

use super::{Mismatch, Tolerance, compare};
use ptxc_core::{DType, HostTensor, Idx};
use ptxc_graph::GraphOutputIndex;
use thiserror::Error;

/// Why a program's outputs do not match their references.
#[derive(Clone, PartialEq, Debug, Error)]
pub enum OutputsMismatch {
    /// There are more or fewer outputs than references.
    #[error("{actual} outputs, expected {expected}")]
    Count {
        /// How many outputs there are.
        actual: usize,
        /// How many references there are.
        expected: usize,
    },
    /// The first output that does not match its reference.
    #[error("output {}: {mismatch}", .index.index())]
    Output {
        /// Its position in the outputs.
        index: GraphOutputIndex,
        /// How it differs.
        mismatch: Mismatch,
    },
}

/// Compares each of `actual` with its reference in `expected`, under the
/// tolerance `tolerance` gives for the reference's element type.
pub fn compare_outputs(
    actual: &[HostTensor],
    expected: &[HostTensor],
    tolerance: impl Fn(DType) -> Tolerance,
) -> Result<(), OutputsMismatch> {
    if actual.len() != expected.len() {
        return Err(OutputsMismatch::Count { actual: actual.len(), expected: expected.len() });
    }
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        compare(actual, expected, tolerance(expected.dtype())).map_err(|mismatch| {
            OutputsMismatch::Output { index: GraphOutputIndex::new(index), mismatch }
        })?;
    }
    Ok(())
}
