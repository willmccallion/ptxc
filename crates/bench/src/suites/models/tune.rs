//! `ptxc-bench tune`: each case of `bench/models.json` tuned on the GPU for
//! a trial budget, as `ptxc tune` tunes a model, its records appended to
//! one tuning database that `ptxc-bench models --tuning-db` then times, and
//! each case's trials and wall time written beside the other results.

use super::cases::{ModelCase, ModelParams, cases};
use super::{ModelsError, lowered};
use crate::clocks::{GpuIdentity, ensure_idle};
use crate::results::{Environment, Framework};
use ptxc_autotune::{
    Boosting, GpuMeasurer, LearnedModel, RoundReport, Timing, Tuner, Tuning, tasks,
};
use ptxc_compiler::TuningRecord;
use ptxc_cuda::{Device, DeviceOrdinal, Driver};
use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The schema version of the tuning results.
const SCHEMA: u32 = 1;

/// The suite's arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct TuneArgs {
    /// The directory the results are written to.
    #[arg(long, default_value = "bench/results/scratch")]
    pub(crate) out: PathBuf,
    /// Only the cases whose ids contain this, such as `resnet50` or `f16/b8`.
    #[arg(long)]
    pub(crate) only: Option<String>,
    /// The points each case measures.
    #[arg(long)]
    pub(crate) trials: usize,
    /// The tuning records: read to resume, every measurement appended.
    #[arg(long, value_name = "FILE.jsonl")]
    pub(crate) tuning_db: PathBuf,
    /// The points a round measures.
    #[arg(long, default_value_t = 16)]
    pub(crate) round: usize,
}

/// Every case tuned, as `tune-ptxc.json` holds them.
#[derive(Serialize)]
struct TuneResults {
    schema: u32,
    suite: &'static str,
    framework: Framework,
    environment: Environment,
    cases: Vec<TunedCase>,
}

/// One case: its parameters, the trials it measured and how long it took.
#[derive(Serialize)]
struct TunedCase {
    id: String,
    params: ModelParams,
    trials: usize,
    tuning_seconds: f64,
}

/// Tunes every selected case, appending to `args.tuning_db`, and writes
/// what each took under `args.out`.
pub(crate) fn run(args: &TuneArgs, repository: &Path) -> Result<(), ModelsError> {
    ensure_idle()?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    let selected: Vec<ModelCase> = cases()?
        .into_iter()
        .filter(|case| args.only.as_ref().is_none_or(|only| case.id().contains(only.as_str())))
        .collect();
    let mut records = read_log(&args.tuning_db)?;
    let mut log = open_log(&args.tuning_db)?;
    let mut tuned = Vec::new();
    for (index, case) in selected.iter().enumerate() {
        eprintln!("[{}/{}] {}", index + 1, selected.len(), case.id());
        tuned.push(tune_case(case, (&device, args), (&mut records, &mut log))?);
    }
    let gpu = GpuIdentity::read()?;
    let results = TuneResults {
        schema: SCHEMA,
        suite: "tune",
        framework: Framework::ptxc(repository)?,
        environment: Environment { gpu: gpu.name, driver: gpu.driver },
        cases: tuned,
    };
    write(&args.out.join("tune-ptxc.json"), &results)
}

/// `case` tuned for `args.trials` on `device`, resuming from `records`
/// and appending each round's to `records` and `log`.
fn tune_case(
    case: &ModelCase,
    (device, args): (&Device, &TuneArgs),
    (records, log): (&mut Vec<TuningRecord>, &mut File),
) -> Result<TunedCase, ModelsError> {
    let compilation = lowered(case)?;
    let target = *compilation.target();
    let measurer = GpuMeasurer::new(device.primary_context(), target, Timing::DEFAULT)?;
    let model = LearnedModel::new(*target.limits(), Boosting::DEFAULT);
    let tuning = Tuning { trials: args.trials, round: args.round, seed: 0 };
    let mut tuner = Tuner::new(tasks(compilation.stages()), (target, measurer), model, tuning);
    if let Some(stale) = tuner.resume(records).first() {
        return Err(stale.clone().into());
    }
    let started = Instant::now();
    let mut trials = 0;
    tuner.tune(|report: RoundReport| {
        trials += report.records.len() + report.failures.len();
        for record in &report.records {
            writeln!(log, "{}", record.to_line()).map_err(|source| tuning_db(args, source))?;
        }
        log.flush().map_err(|source| tuning_db(args, source))?;
        records.extend(report.records);
        Ok::<(), ModelsError>(())
    })?;
    let tuning_seconds = started.elapsed().as_secs_f64();
    Ok(TunedCase { id: case.id(), params: case.params(), trials, tuning_seconds })
}

/// Every record in the file at `path`, or none where there is no file.
fn read_log(path: &Path) -> Result<Vec<TuningRecord>, ModelsError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(TuningRecord::parse_all(&text)?),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(ModelsError::TuningDb { path: path.display().to_string(), source }),
    }
}

/// The file at `path`, created with its directory if absent, to append
/// records to.
fn open_log(path: &Path) -> Result<File, ModelsError> {
    let failed = |source| ModelsError::TuningDb { path: path.display().to_string(), source };
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory).map_err(failed)?;
    }
    OpenOptions::new().create(true).append(true).open(path).map_err(failed)
}

/// The error of writing `args.tuning_db`.
fn tuning_db(args: &TuneArgs, source: std::io::Error) -> ModelsError {
    ModelsError::TuningDb { path: args.tuning_db.display().to_string(), source }
}

/// `results` written to `path` as indented JSON, its directory created.
fn write(path: &Path, results: &TuneResults) -> Result<(), ModelsError> {
    let failed = |source| ModelsError::TuningDb { path: path.display().to_string(), source };
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory).map_err(failed)?;
    }
    let text = serde_json::to_string_pretty(results).map_err(ModelsError::TuneResults)? + "\n";
    std::fs::write(path, text).map_err(failed)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{open_log, read_log};
    use std::io::Write;

    #[test]
    fn a_tuning_db_not_there_yet_holds_no_records_and_opens_with_its_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new").join("records.jsonl");

        let earlier = read_log(&path).unwrap();
        writeln!(open_log(&path).unwrap(), "line").unwrap();

        assert_eq!(earlier, Vec::new());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "line\n");
    }

    #[test]
    fn a_tuning_db_that_does_not_read_is_an_error_naming_its_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.jsonl");
        std::fs::write(&path, "not json\n").unwrap();

        let error = read_log(&path).unwrap_err();

        assert!(error.to_string().contains("line 1"), "{error}");
    }
}
