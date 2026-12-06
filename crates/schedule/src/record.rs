//! `TuningRecord` and `WorkloadKey`: the best trace found for a workload on
//! a target, and the JSON-lines file the tuner appends records to and the
//! compiler reads, as Ansor's records log is.

use ptxc_core::Microseconds;
use ptxc_loop::{
    ComputeDef, Schedule, ScheduleError, TraceError, Validated, parse_trace, print_compute,
};
use ptxc_target::{SmVersion, Target};
use serde::Deserialize;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use thiserror::Error;

/// FNV-1a's 64-bit offset basis and prime.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// A workload: a hash of a compute definition's text without its name, so
/// the same stage in two models, or twice in one, shares a key.
///
/// Two definitions that collide share records; a schedule never changes
/// what a definition computes, so a wrong trace costs only time, and one
/// whose names do not fit is not replayed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WorkloadKey(u64);

impl WorkloadKey {
    /// The key of `compute`.
    pub fn of(compute: &ComputeDef) -> Self {
        let text = print_compute(compute);
        let named = format!("compute {}(", compute.name());
        let unnamed = text.replacen(&named, "compute (", 1);
        Self(fnv1a(unnamed.as_bytes()))
    }
}

impl fmt::Display for WorkloadKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// FNV-1a over `bytes`: stable across builds and platforms, unlike the
/// standard library's hasher.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME))
}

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
        let key = u64::from_str_radix(&line.key, 16)
            .map_err(|_| format!("`{}` is not a workload key", line.key))?;
        let target =
            sm_version(&line.target).ok_or_else(|| format!("`{}` is not a target", line.target))?;
        if !line.latency_us.is_finite() || line.latency_us < 0.0 {
            return Err(format!("{} is not a latency", line.latency_us));
        }
        Ok(Self {
            key: WorkloadKey(key),
            target,
            trace: line.trace,
            latency: Microseconds::new(line.latency_us),
        })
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
        for (at, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let record = TuningRecord::from_line(line)
                .map_err(|reason| RecordError { line: at + 1, reason })?;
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

    /// The schedule `compute`'s fastest record on `target` replays to, if
    /// it has one: `None` without one, and why where its trace does not
    /// replay on `compute` or validate for `target`.
    pub fn schedule(
        &self,
        compute: &Arc<ComputeDef>,
        target: &Target,
    ) -> Option<Result<Schedule<Validated>, StaleRecord>> {
        let key = WorkloadKey::of(compute);
        let record = self.best(key, target.sm())?;
        let replayed = parse_trace(Arc::clone(compute), &record.trace)
            .map_err(StaleReason::from)
            .and_then(|schedule| schedule.validate(target).map_err(StaleReason::from));
        Some(replayed.map_err(|reason| StaleRecord { key, reason }))
    }
}

#[cfg(test)]
mod tests {
    use super::{fnv1a, sm_version};
    use ptxc_target::SmVersion;

    #[test]
    fn fnv1a_hashes_as_its_reference_vectors_do() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn a_target_reads_back_from_how_it_prints() {
        for sm in [SmVersion::new(8, 9), SmVersion::new(12, 0), SmVersion::new(7, 5)] {
            assert_eq!(sm_version(&sm.to_string()), Some(sm));
        }
        assert_eq!(sm_version("sm_"), None);
        assert_eq!(sm_version("compute_89"), None);
    }
}
