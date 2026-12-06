//! Looks up tuning records for each workload; never measures.

use crate::error::CompileError;
use ptxc_loop::{ComputeDef, LoweredKernel};
use ptxc_schedule::{StaleRecord, TuningRecords, default_schedule};
use ptxc_target::Target;
use std::sync::Arc;

/// `compute` lowered under its fastest record's schedule for `target`, or
/// under its default schedule where it has none, or none that still
/// applies, which is returned with the kernel.
pub(crate) fn stage_kernel(
    compute: &Arc<ComputeDef>,
    records: &TuningRecords,
    target: &Target,
) -> Result<(LoweredKernel, Option<StaleRecord>), CompileError> {
    let stale = match records.schedule(compute, target) {
        Some(Ok(tuned)) => return Ok((tuned.lower(), None)),
        Some(Err(stale)) => Some(stale),
        None => None,
    };
    Ok((default_schedule(Arc::clone(compute), target)?.lower(), stale))
}
