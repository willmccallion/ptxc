//! `TuningRecord`: the best trace found for a workload on a target, and the JSON-lines file the tuner appends records to and the
//! compiler reads, as Ansor's records log is.

use crate::workload::Workload;
use ptxc_core::Microseconds;
use ptxc_loop::{
    ChainScheduleError, LoweredKernel, ScheduleError, TraceError, WorkloadKey, parse_chain_trace,
    parse_trace,
};
use ptxc_target::{SmVersion, Target};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;

/// The best trace found for a workload on a target, and its latency.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningRecord {
    /// The workload.
    pub key: WorkloadKey,
    /// The target it was measured on.
    pub target: SmVersion,
    /// The trace, as `print_trace` writes it.
    pub trace: String,
    /// Its measured latency.
    pub latency: Microseconds,
}

/// A record line as the file holds it.
#[derive(Deserialize)]
struct RecordLine {
    key: String,
    target: String,
    trace: String,
    latency_us: f64,
}

/// A record file's line that does not read as a record.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("tuning record line {line}: {reason}")]
pub struct RecordError {
    /// The line, from 1.
    pub line: usize,
    /// Why it does not read.
    pub reason: String,
}

impl TuningRecord {
    /// The record as one line of JSON.
    pub fn to_line(&self) -> String {
        serde_json::json!({
            "key": self.key.to_string(),
            "target": self.target.to_string(),
            "trace": self.trace,
            "latency_us": self.latency.get(),
        })
        .to_string()
    }

    /// The record `text`, one line of JSON, holds.
    fn from_line(text: &str) -> Result<Self, String> {
        let line: RecordLine = serde_json::from_str(text).map_err(|error| error.to_string())?;
        let key: WorkloadKey =
            line.key.parse().map_err(|_| format!("`{}` is not a workload key", line.key))?;
        let target =
            sm_version(&line.target).ok_or_else(|| format!("`{}` is not a target", line.target))?;
        if !line.latency_us.is_finite() || line.latency_us < 0.0 {
            return Err(format!("{} is not a latency", line.latency_us));
        }
        Ok(Self { key, target, trace: line.trace, latency: Microseconds::new(line.latency_us) })
    }

    /// Every record of `text`, a file of JSON lines, in order; blank lines
    /// are skipped.
    pub fn parse_all(text: &str) -> Result<Vec<Self>, RecordError> {
        let lines = text.lines().enumerate().filter(|(_, line)| !line.trim().is_empty());
        lines
            .map(|(at, line)| {
                Self::from_line(line).map_err(|reason| RecordError { line: at + 1, reason })
            })
            .collect()
    }

    /// The kernel of the schedule the record's trace replays to on
    /// `workload`, validated for `target`; or why it does not apply.
    pub fn replay(
        &self,
        workload: &Workload,
        target: &Target,
    ) -> Result<LoweredKernel, StaleRecord> {
        let kernel = match workload {
            Workload::Stage(compute) => parse_trace(Arc::clone(compute), &self.trace)
                .map_err(StaleReason::from)
                .and_then(|schedule| Ok(schedule.validate(target)?.lower())),
            Workload::Chain(chain) => parse_chain_trace(Arc::clone(chain), &self.trace)
                .map_err(StaleReason::from)
                .and_then(|schedule| Ok(schedule.validate(target)?.lower())),
        };
        kernel.map_err(|reason| StaleRecord { key: self.key, reason })
    }
}

/// `sm_<major><minor>`, as `SmVersion` prints, the minor its last digit.
fn sm_version(text: &str) -> Option<SmVersion> {
    let digits = text.strip_prefix("sm_")?;
    let (major, minor) = digits.split_at(digits.len().checked_sub(1)?);
    Some(SmVersion::new(major.parse().ok()?, minor.parse().ok()?))
}

/// The fastest record for each workload and target.
#[derive(Clone, Debug, Default)]
pub struct TuningRecords {
    best: HashMap<(WorkloadKey, SmVersion), TuningRecord>,
}

/// A record whose trace no longer builds a schedule for its workload.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("the tuning record for workload {key} does not apply: {reason}")]
pub struct StaleRecord {
    /// The workload.
    pub key: WorkloadKey,
    /// Why its trace does not apply.
    pub reason: StaleReason,
}

/// Why a record's trace does not apply to its workload.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum StaleReason {
    /// A line of the trace does not replay.
    #[error(transparent)]
    Replay(#[from] TraceError),
    /// The trace replays to a schedule the target does not run.
    #[error(transparent)]
    Invalid(#[from] ScheduleError),
    /// The trace replays to a chain's schedule the target does not run.
    #[error(transparent)]
    InvalidChain(#[from] ChainScheduleError),
}

impl TuningRecords {
    /// No records.
    pub fn new() -> Self {
        Self::default()
    }

    /// The records of `text`, a file of JSON lines, the fastest kept for
    /// each workload and target; blank lines are skipped.
    pub fn parse(text: &str) -> Result<Self, RecordError> {
        let mut records = Self::new();
        for record in TuningRecord::parse_all(text)? {
            records.insert(record);
        }
        Ok(records)
    }

    /// Keeps `record` if it is the first for its workload and target, or
    /// faster than the one kept.
    pub fn insert(&mut self, record: TuningRecord) {
        let slot = (record.key, record.target);
        let faster = self.best.get(&slot).is_none_or(|kept| record.latency < kept.latency);
        if faster {
            let _replaced = self.best.insert(slot, record);
        }
    }

    /// The fastest record for `key` on `target`.
    pub fn best(&self, key: WorkloadKey, target: SmVersion) -> Option<&TuningRecord> {
        self.best.get(&(key, target))
    }

    /// The kernel `workload`'s fastest record on `target` replays to, if
    /// it has one: `None` without one, and why where its trace does not
    /// replay on `workload` or validate for `target`.
    pub fn kernel(
        &self,
        workload: &Workload,
        target: &Target,
    ) -> Option<Result<LoweredKernel, StaleRecord>> {
        let record = self.best(workload.key(), target.sm())?;
        Some(record.replay(workload, target))
    }
}

#[cfg(test)]
mod tests {
    use super::sm_version;
    use ptxc_target::SmVersion;

    #[test]
    fn a_target_reads_back_from_how_it_prints() {
        for sm in [SmVersion::new(8, 9), SmVersion::new(12, 0), SmVersion::new(7, 5)] {
            assert_eq!(sm_version(&sm.to_string()), Some(sm));
        }
        assert_eq!(sm_version("sm_"), None);
        assert_eq!(sm_version("compute_89"), None);
    }
}
