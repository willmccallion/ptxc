//! Looks up tuning records for each workload; never measures.

use ptxc_loop::LoweredKernel;
use ptxc_schedule::{StaleRecord, TuningRecords, Workload};
use ptxc_target::Target;

/// `workload` lowered under its fastest record's schedule for `target`, if
/// it has a record that still applies; a record that does not is added to
/// `stale`.
pub(crate) fn recorded_kernel(
    workload: &Workload,
    (records, target): (&TuningRecords, &Target),
    stale: &mut Vec<StaleRecord>,
) -> Option<LoweredKernel> {
    match records.kernel(workload, target)? {
        Ok(kernel) => Some(kernel),
        Err(record) => {
            stale.push(record);
            None
        }
    }
}
