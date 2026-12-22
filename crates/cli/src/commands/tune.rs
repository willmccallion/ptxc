//! `ptxc tune`: autotunes a model's workloads on GPU 0, appending every
//! measurement to a tuning database that `ptxc compile --tuning-db` reads.

use crate::args::TuneArgs;
use crate::commands::compile::lowered;
use crate::ui;
use anyhow::Context;
use ptxc_autotune::{
    Boosting, GpuMeasurer, LearnedModel, RoundReport, Task, Timing, Tuner, Tuning, tasks,
};
use ptxc_compiler::{TuningRecord, WorkloadKey};
use ptxc_core::Microseconds;
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_onnx::ImportOptions;
use ptxc_target::Target;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;
use std::process::ExitCode;

/// Tunes `args.model` for `args.trials` measurements, resuming from and
/// appending to `args.tuning_db`.
pub(crate) fn run(args: &TuneArgs) -> anyhow::Result<ExitCode> {
    ui::section("Tune");
    ui::header("Model", &args.model.display().to_string());
    let symbolic_dims = args.dims.iter().cloned().collect();
    let compilation =
        lowered(&args.model, ImportOptions { symbolic_dims, ..ImportOptions::default() })?;
    let tasks = tasks(compilation.workloads());
    ui::stat("Tasks", &tasks.len().to_string());
    let mut progress: Vec<TaskProgress> = tasks.iter().map(TaskProgress::new).collect();
    let earlier = read_log(&args.tuning_db)?;
    ui::stat("Earlier records", &earlier.len().to_string());
    let mut tuner = tuner(tasks, *compilation.target(), args)?;
    for stale in tuner.resume(&earlier) {
        ui::warning(&stale.to_string());
    }
    let mut log = open_log(&args.tuning_db)?;
    let mut round = 0;
    tuner.tune(|report| {
        round += 1;
        let Some(task) = progress.iter_mut().find(|task| task.key == report.task) else {
            anyhow::bail!("round {round} tuned workload {}, which is no task", report.task);
        };
        task.add(&report);
        describe(round, &task.name, &report);
        append(&mut log, &report.records)
            .with_context(|| format!("writing {}", args.tuning_db.display()))
    })?;
    summarize(&progress);
    Ok(ExitCode::SUCCESS)
}

/// A tuner of `tasks` for `target`, measuring on GPU 0, spending as `args`
/// say.
fn tuner(tasks: Vec<Task>, target: Target, args: &TuneArgs) -> anyhow::Result<Tuner<GpuMeasurer>> {
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    let measurer = GpuMeasurer::new(device.primary_context(), target, Timing::DEFAULT)?;
    let model = LearnedModel::new(*target.limits(), Boosting::DEFAULT);
    let tuning = Tuning { trials: args.trials, round: args.round, seed: args.seed };
    Ok(Tuner::new(tasks, (target, measurer), model, tuning))
}

/// Every record in the file at `path`, or none where there is no file.
pub(crate) fn read_log(path: &Path) -> anyhow::Result<Vec<TuningRecord>> {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            TuningRecord::parse_all(&text).with_context(|| format!("reading {}", path.display()))
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

/// The file at `path`, created if absent, to append records to.
fn open_log(path: &Path) -> anyhow::Result<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))
}

/// Appends `records` to `log`, one line each, and flushes them, so a run
/// stopped early keeps every round it finished.
fn append(log: &mut File, records: &[TuningRecord]) -> std::io::Result<()> {
    for record in records {
        writeln!(log, "{}", record.to_line())?;
    }
    log.flush()
}

/// A task's name and weight, its default schedule's latency, and its best.
struct TaskProgress {
    key: WorkloadKey,
    name: String,
    occurrences: u32,
    default: Option<Microseconds>,
    best: Option<Microseconds>,
}

impl TaskProgress {
    fn new(task: &Task) -> Self {
        let name = task.workload.name().to_string();
        Self { key: task.key, name, occurrences: task.occurrences, default: None, best: None }
    }

    /// Takes `report`'s best, and at the task's first round its first
    /// record as the default's: a first round measures the default first.
    fn add(&mut self, report: &RoundReport) {
        if self.best.is_none() {
            self.default = report.records.first().map(|record| record.latency);
        }
        self.best = report.best;
    }
}

/// One line for round `round` of task `name`: what it measured, and its
/// best.
fn describe(round: usize, name: &str, report: &RoundReport) {
    let best =
        report.best.map_or_else(|| "none".to_owned(), |best| format!("{:.2} µs", best.get()));
    let (measured, failed) = (report.records.len(), report.failures.len());
    let summary = format!("{measured} measured, {failed} failed, best {best}");
    ui::stat(&format!("Round {round} {name}"), &summary);
    for failure in &report.failures {
        log::debug!("{name}: {failure}");
    }
}

/// Each tuned task's default and best latency, and their sums over those
/// tasks, each counted as often as the model runs it.
fn summarize(progress: &[TaskProgress]) {
    ui::section("Tuned");
    let (mut defaults, mut bests) = (0.0, 0.0);
    for task in progress {
        let (Some(default), Some(best)) = (task.default, task.best) else { continue };
        let label = format!("{} x{}", task.name, task.occurrences);
        ui::stat(&label, &format!("{:.2} -> {:.2} µs", default.get(), best.get()));
        let weight = f64::from(task.occurrences);
        defaults = weight.mul_add(default.get(), defaults);
        bests = weight.mul_add(best.get(), bests);
    }
    ui::stat("Tuned kernels", &format!("{defaults:.1} -> {bests:.1} µs"));
}
