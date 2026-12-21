//! `ptxc-bench models`: whole models, each exported model compiled for each
//! of its batch sizes and timed on the graphed executor from inputs already
//! on the device to outputs on the device, with the host copies of the
//! inputs and outputs timed apart (BENCHMARKING.md). The graphed outputs
//! are checked against the eager executor's before a case is timed.

pub(crate) mod build;
mod cases;
mod inputs;
pub(crate) mod tune;

use super::Timing;
use crate::clocks::{ClockError, GpuIdentity, ensure_idle};
use crate::results::{Case, Framework, Results, ResultsError};
use cases::{ModelCase, ModelParams, cases};
use inputs::inputs;
use ptxc_compiler::{Compilation, Lowered, RecordError, StaleRecord, TuningRecords};
use ptxc_core::{ByteSize, HostTensor};
use ptxc_cuda::{Context, CudaError, Device, DeviceBuffer, DeviceOrdinal, Driver, Stream};
use ptxc_program::Program;
use ptxc_runtime::{Executor, load};
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::compare::{Tolerance, compare_outputs};
use ptxc_testkit::data::{DataError, model};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Why the suite stopped.
#[derive(Debug, Error)]
pub(crate) enum ModelsError {
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error(transparent)]
    Clock(#[from] ClockError),
    #[error(transparent)]
    Results(#[from] ResultsError),
    #[error(transparent)]
    Data(#[from] DataError),
    #[error("reading bench/models.json: {0}")]
    Definition(#[from] serde_json::Error),
    #[error("reading {path}: {source}")]
    Model { path: String, source: std::io::Error },
    #[error("compiling the model: {0}")]
    Compile(#[from] ptxc_compiler::CompileError),
    #[error("running the model: {0}")]
    Runtime(#[from] ptxc_runtime::RuntimeError),
    #[error(transparent)]
    Target(#[from] ptxc_target::UnsupportedSm),
    #[error("a model takes an input bench/models.json gives no values for")]
    Inputs,
    #[error("a run's bytes do not fit the host")]
    TooLarge,
    #[error("{} results failed their checks:\n{}", .0.len(), .0.join("\n"))]
    Failed(Vec<String>),
    #[error("reading {path}: {source}")]
    TuningDb { path: String, source: std::io::Error },
    #[error(transparent)]
    Records(#[from] RecordError),
    #[error(transparent)]
    Stale(#[from] StaleRecord),
    #[error("encoding the results: {0}")]
    Encode(serde_json::Error),
    #[error("writing {path}: {source}")]
    Write { path: String, source: std::io::Error },
    #[error(
        "set CUDA_CACHE_DISABLE=1, so each load compiles the PTX rather than reading the driver's cache"
    )]
    JitCache,
}

/// The suite's arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct ModelsArgs {
    /// The directory the results are written to.
    #[arg(long, default_value = "bench/results/scratch")]
    pub(crate) out: PathBuf,
    /// Only the cases whose ids contain this, such as `resnet50` or `f16/b8`.
    #[arg(long)]
    pub(crate) only: Option<String>,
    /// Tuning records whose schedules replace the defaults, the results
    /// written as `ptxc-tuned`'s.
    #[arg(long, value_name = "FILE.jsonl")]
    pub(crate) tuning_db: Option<PathBuf>,
}

/// Runs the suite and writes ptxc's results under `args.out`, recording
/// `repository`'s commit.
pub(crate) fn run(args: &ModelsArgs, repository: &Path) -> Result<(), ModelsError> {
    ensure_idle()?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    let selected: Vec<ModelCase> = cases()?
        .into_iter()
        .filter(|case| args.only.as_ref().is_none_or(|only| case.id().contains(only.as_str())))
        .collect();
    let records = args.tuning_db.as_deref().map(read_records).transpose()?;
    let (mut timed, mut failed) = (Vec::new(), Vec::new());
    for (index, case) in selected.iter().enumerate() {
        eprintln!("[{}/{}] {}", index + 1, selected.len(), case.id());
        match run_case(case, records.as_ref(), &device)? {
            Ok(cases) => timed.extend(cases),
            Err(message) => failed.push(format!("{}: {message}", case.id())),
        }
    }
    let framework = Framework::ptxc(repository)?;
    let framework = if records.is_some() { framework.tuned() } else { framework };
    let file = format!("models-{}.json", framework.name);
    let results = Results::new("models", framework, GpuIdentity::read()?, timed);
    results.write(&args.out.join(file))?;
    if failed.is_empty() { Ok(()) } else { Err(ModelsError::Failed(failed)) }
}

/// The tuning records in the file at `path`.
fn read_records(path: &Path) -> Result<TuningRecords, ModelsError> {
    let text = std::fs::read_to_string(path)
        .map_err(|source| ModelsError::TuningDb { path: path.display().to_string(), source })?;
    Ok(TuningRecords::parse(&text)?)
}

/// `case` compiled, its stages taking `records`' schedules where given,
/// checked and timed: the replay, and the inputs' and outputs' host
/// copies; or how the graphed outputs differ from the eager ones.
fn run_case(
    case: &ModelCase,
    records: Option<&TuningRecords>,
    device: &Device,
) -> Result<Result<[Case<ModelParams>; 3], String>, ModelsError> {
    let program = compile(case, records)?;
    let inputs = inputs(&program, &case.integer_inputs).ok_or(ModelsError::Inputs)?;
    let eager = Executor::eager(load(program, device)?);
    let expected = eager.run(&inputs)?;
    let mut graphed = eager.capture()?;
    graphed.stage(&inputs)?;
    graphed.enqueue()?;
    let replayed = graphed.outputs()?;
    if let Err(mismatch) = compare_outputs(&replayed, &expected, |_| Tolerance::Exact) {
        return Ok(Err(format!("graphed against eager: {mismatch}")));
    }
    let context = device.primary_context();
    let run = Timing { context: &context, stream: graphed.stream() }
        .case((case.id(), case.params()), || Ok::<(), ModelsError>(graphed.enqueue()?))?;
    let stream = context.stream()?;
    let copies = Timing { context: &context, stream: &stream };
    let (sent, received) = (host_bytes(&inputs), host_bytes(&replayed));
    let upload = copy_in(&context, &stream, &sent)?;
    let download = copy_out(&context, &stream, &received)?;
    let upload = copies.case((format!("{}/upload", case.id()), case.params()), upload)?;
    let download = copies.case((format!("{}/download", case.id()), case.params()), download)?;
    Ok(Ok([run, upload, download]))
}

/// `case`'s model compiled for its batch, for `sm_89`, its stages taking
/// `records`' schedules where given; a record that no longer applies is an
/// error, as the run would not time what was tuned.
fn compile(case: &ModelCase, records: Option<&TuningRecords>) -> Result<Program, ModelsError> {
    let lowered = lowered(case)?;
    let scheduled = match records {
        Some(records) => lowered.schedule_with(records)?,
        None => lowered.schedule()?,
    };
    if let Some(stale) = scheduled.stale_records().first() {
        return Err(stale.clone().into());
    }
    Ok(scheduled.emit()?)
}

/// `case`'s model imported for its batch, for `sm_89`, and lowered up to
/// scheduling.
fn lowered(case: &ModelCase) -> Result<Compilation<Lowered>, ModelsError> {
    let path = model(case.export)?;
    let onnx = std::fs::read(&path)
        .map_err(|source| ModelsError::Model { path: path.display().to_string(), source })?;
    let target = preset(SmVersion::SM_89)?;
    Ok(Compilation::import(&onnx, &case.import_options(), target)?
        .optimize()?
        .partition()?
        .lower()?)
}

/// `results` written to `path` as indented JSON, its directory created.
fn write_json(path: &Path, results: &impl serde::Serialize) -> Result<(), ModelsError> {
    let failed = |source| ModelsError::Write { path: path.display().to_string(), source };
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory).map_err(failed)?;
    }
    let text = serde_json::to_string_pretty(results).map_err(ModelsError::Encode)? + "\n";
    std::fs::write(path, text).map_err(failed)
}

/// The tensors' bytes, as one host buffer: what a run copies in or out.
fn host_bytes(tensors: &[HostTensor]) -> Vec<u8> {
    tensors.iter().flat_map(|tensor| tensor.data().to_le_bytes()).collect()
}

/// A device buffer of `context` as large as `bytes`.
fn device_buffer(context: &Context, bytes: &[u8]) -> Result<DeviceBuffer, ModelsError> {
    let size = u64::try_from(bytes.len()).map_err(|_| ModelsError::TooLarge)?;
    Ok(context.alloc(ByteSize::new(size))?)
}

/// A copy of `bytes` into a device buffer their size on `stream`, to time.
fn copy_in<'a>(
    context: &Context,
    stream: &'a Stream,
    bytes: &'a [u8],
) -> Result<impl FnMut() -> Result<(), ModelsError> + 'a, ModelsError> {
    let mut device = device_buffer(context, bytes)?;
    Ok(move || Ok(stream.copy_from_host(bytes, &mut device)?))
}

/// A copy of a device buffer the size of `bytes` into a host buffer on
/// `stream`, to time.
fn copy_out<'a>(
    context: &Context,
    stream: &'a Stream,
    bytes: &[u8],
) -> Result<impl FnMut() -> Result<(), ModelsError> + 'a, ModelsError> {
    let device = device_buffer(context, bytes)?;
    let mut host = bytes.to_vec();
    Ok(move || Ok(stream.copy_to_host(&device, &mut host)?))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{ModelsError, host_bytes, read_records, write_json};
    use ptxc_core::HostTensor;

    #[test]
    fn a_run_copies_its_tensors_bytes_back_to_back_little_endian() {
        let tensors =
            [HostTensor::vector(vec![1_i32, -2].into()), HostTensor::vector(vec![3_u8].into())];

        assert_eq!(host_bytes(&tensors), [1, 0, 0, 0, 0xfe, 0xff, 0xff, 0xff, 3]);
    }

    #[test]
    fn a_tuning_db_to_replay_must_exist() {
        let dir = tempfile::tempdir().unwrap();

        let missing = read_records(&dir.path().join("none.jsonl"));

        assert!(matches!(missing, Err(ModelsError::TuningDb { .. })), "{missing:?}");
    }

    #[test]
    fn results_are_written_as_indented_json_in_a_directory_made_for_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new").join("results.json");

        write_json(&path, &serde_json::json!({"suite": "build", "cases": [1]})).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, "{\n  \"cases\": [\n    1\n  ],\n  \"suite\": \"build\"\n}\n");
    }
}
