//! `ptxc compile`: ONNX model to Program.

use crate::args::CompileArgs;
use crate::ui;
use anyhow::Context;
use ptxc_compiler::{Compilation, Imported, Lowered, TuningRecords, arena_use};
use ptxc_core::{Dim, Shape};
use ptxc_onnx::ImportOptions;
use ptxc_program::Program;
use ptxc_target::{SmVersion, preset};
use std::path::Path;
use std::process::ExitCode;

/// Compiles `args.model` and writes the program file.
pub(crate) fn run(args: &CompileArgs) -> anyhow::Result<ExitCode> {
    ui::section("Compile");
    ui::header("Model", &args.model.display().to_string());
    let records = match &args.tuning_db {
        Some(path) => read_records(path)?,
        None => TuningRecords::new(),
    };
    let program = compile_tuned(&args.model, &args.dims, &records)?;
    let bytes = ptxc_program::save(&program).context("encoding the program")?;
    std::fs::write(&args.out, &bytes).with_context(|| format!("writing {}", args.out.display()))?;
    describe(&program)?;
    ui::stat("Written", &args.out.display().to_string());
    Ok(ExitCode::SUCCESS)
}

/// The tuning records in the file at `path`.
fn read_records(path: &Path) -> anyhow::Result<TuningRecords> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    TuningRecords::parse(&text).with_context(|| format!("reading {}", path.display()))
}

/// The program for the ONNX model at `path`, its symbolic dimensions sized
/// by `dims`, for `sm_89`.
pub(crate) fn compile_model(path: &Path, dims: &[(String, Dim)]) -> anyhow::Result<Program> {
    compile_tuned(path, dims, &TuningRecords::new())
}

/// As `compile_model`, each stage with a record in `records` taking its
/// schedule.
fn compile_tuned(
    path: &Path,
    dims: &[(String, Dim)],
    records: &TuningRecords,
) -> anyhow::Result<Program> {
    let symbolic_dims = dims.iter().cloned().collect();
    compile_with(path, ImportOptions { symbolic_dims, ..ImportOptions::default() }, records)
}

/// The program for the ONNX model at `path`, imported with `options` and
/// its external data read from beside it, for `sm_89`, each stage with a
/// record in `records` taking its schedule. A record that no longer
/// applies is reported, and its stage takes its default.
pub(crate) fn compile_with(
    path: &Path,
    options: ImportOptions,
    records: &TuningRecords,
) -> anyhow::Result<Program> {
    let compiling = || format!("compiling {}", path.display());
    let scheduled = lowered(path, options)?.schedule_with(records).with_context(compiling)?;
    for stale in scheduled.stale_records() {
        ui::warning(&stale.to_string());
    }
    scheduled.emit().with_context(compiling)
}

/// The ONNX model at `path`, imported with `options` and its external data
/// read from beside it, lowered for `sm_89` up to scheduling.
pub(crate) fn lowered(path: &Path, options: ImportOptions) -> anyhow::Result<Compilation<Lowered>> {
    imported(path, options)?
        .optimize()
        .and_then(|optimized| optimized.partition()?.lower())
        .with_context(|| format!("compiling {}", path.display()))
}

/// The ONNX model at `path`, imported for `sm_89` with `options` and its
/// external data read from beside it.
pub(crate) fn imported(
    path: &Path,
    options: ImportOptions,
) -> anyhow::Result<Compilation<Imported>> {
    let onnx = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let options = ImportOptions { model_dir: path.parent().map(Path::to_path_buf), ..options };
    let target = preset(SmVersion::SM_89)?;
    Compilation::import(&onnx, &options, target)
        .with_context(|| format!("compiling {}", path.display()))
}

/// The program's shape: kernels, memory and bindings.
pub(crate) fn describe(program: &Program) -> anyhow::Result<()> {
    ui::stat("Kernels", &program.kernels().len().to_string());
    let arena = arena_use(program).context("measuring the arena")?;
    ui::stat("Arena", &format!("{} bytes", arena.size.get()));
    ui::stat("Arena lower bound", &format!("{} bytes", arena.lower_bound.get()));
    ui::stat("Constants", &format!("{} bytes", program.constants().len()));
    for binding in program.inputs() {
        ui::stat("Input", &format!("{} {}", binding.name, extents(&binding.shape)));
    }
    for binding in program.outputs() {
        ui::stat("Output", &format!("{} {}", binding.name, extents(&binding.shape)));
    }
    Ok(())
}

/// A shape as its extents, such as `[2, 4]`.
pub(crate) fn extents(shape: &Shape) -> String {
    let extents: Vec<String> = shape.dims().iter().map(|dim| dim.get().to_string()).collect();
    format!("[{}]", extents.join(", "))
}
