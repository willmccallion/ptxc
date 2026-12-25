//! `ptxc check-model`: a target model's accuracy on real data, compiled and
//! run on GPU 0, against PyTorch running the module the model was exported
//! from (TESTING.md, D89).

mod classification;
mod imagenet;
mod likelihood;
mod outputs;
mod perplexity;
pub(crate) mod quantized;
mod score;
mod sentiment;
mod tally;

use crate::args::{CheckModelArgs, ModelPrecision, TargetModel};
use crate::commands::compile::{compile_with, describe};
use crate::ui;
use ptxc_compiler::TuningRecords;
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_onnx::ImportOptions;
use ptxc_runtime::{Eager, Executor, load};
use ptxc_testkit::data::Precision;
use ptxc_testkit::reference::LanguageModel;
use std::path::Path;
use std::process::ExitCode;

/// The exit code when the model's accuracy is outside its bounds.
pub(super) const OUTSIDE_BOUNDS: u8 = 1;

/// Checks `args.model` in `args.dtype`, and fails outside its bounds.
pub(crate) fn run(args: &CheckModelArgs) -> anyhow::Result<ExitCode> {
    ui::section("Check model");
    let precision = match args.dtype {
        ModelPrecision::F32 => Precision::F32,
        ModelPrecision::F16 => Precision::F16,
        ModelPrecision::Bf16 => Precision::Bf16,
        ModelPrecision::Bf16Int8 => Precision::Bf16Int8,
        ModelPrecision::Bf16Int4 => Precision::Bf16Int4,
        ModelPrecision::Bf16SmoothInt8 => Precision::Bf16SmoothInt8,
    };
    let passed = match args.model {
        TargetModel::Resnet50 => imagenet::check(precision)?,
        TargetModel::BertBase => outputs::check(precision)?,
        TargetModel::BertSst2 => sentiment::check(precision)?,
        TargetModel::Gpt2 => perplexity::check(LanguageModel::Gpt2, precision)?,
        TargetModel::Qwen3 => perplexity::check(LanguageModel::Qwen3, precision)?,
    };
    ui::stat("Result", if passed { "PASS" } else { "FAIL" });
    Ok(if passed { ExitCode::SUCCESS } else { ExitCode::from(OUTSIDE_BOUNDS) })
}

/// The ONNX model at `path`, imported with `options`, compiled and loaded
/// onto GPU 0 to run eagerly.
fn executor(path: &Path, options: ImportOptions) -> anyhow::Result<Executor<Eager>> {
    let program = compile_with(path, options, &TuningRecords::new())?;
    describe(&program)?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    Ok(Executor::eager(load(program, &device)?))
}
