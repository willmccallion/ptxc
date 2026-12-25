//! Benchmark harness: times ptxc against cuBLAS and records results as
//! JSON. The only crate that may load cuBLAS.

mod clocks;
mod cublas;
mod host;
mod problem;
mod results;
mod suites;
mod timing;

use clap::{Parser, Subcommand};
use std::process::ExitCode;
use suites::conv::{self, ConvArgs};
use suites::gemm::{self, GemmArgs};
use suites::generation::{self, GenerationArgs};
use suites::models::build::{self, BuildArgs};
use suites::models::tune::{self, TuneArgs};
use suites::models::{self, ModelsArgs};

/// Times ptxc against its baselines (BENCHMARKING.md).
#[derive(Debug, Parser)]
#[command(name = "ptxc-bench")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// The GEMM sweep against cuBLAS.
    Gemm(GemmArgs),
    /// ResNet-50's convolution layers.
    Conv(ConvArgs),
    /// Whole target models.
    Models(ModelsArgs),
    /// Each target model's case tuned for a trial budget.
    Tune(TuneArgs),
    /// How long each target model's case takes to compile and load.
    Build(BuildArgs),
    /// Qwen3-0.6B reading prompts and writing tokens.
    Generation(GenerationArgs),
}

fn main() -> ExitCode {
    let outcome = std::env::current_dir()
        .map_err(|error| format!("reading the current directory: {error}"))
        .and_then(|repository| match Args::parse().command {
            Command::Gemm(args) => gemm::run(&args, &repository).map_err(|error| error.to_string()),
            Command::Conv(args) => conv::run(&args, &repository).map_err(|error| error.to_string()),
            Command::Models(args) => {
                models::run(&args, &repository).map_err(|error| error.to_string())
            }
            Command::Tune(args) => tune::run(&args, &repository).map_err(|error| error.to_string()),
            Command::Build(args) => {
                build::run(&args, &repository).map_err(|error| error.to_string())
            }
            Command::Generation(args) => {
                generation::run(&args, &repository).map_err(|error| error.to_string())
            }
        });
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ptxc-bench: {error}");
            ExitCode::FAILURE
        }
    }
}
