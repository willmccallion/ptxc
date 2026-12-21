//! `ptxc-bench build`: how long ptxc takes to make each case of
//! `bench/models.json` runnable, against TensorRT's engine builds
//! (BENCHMARKING.md, D128). `ptxc compile`'s work, import to PTX, and the
//! driver's load of the PTX, which compiles it to machine code, are timed
//! apart, each several times, and written beside the other results.

use super::cases::{ModelCase, ModelParams, cases};
use super::{ModelsError, compile, write_json};
use crate::clocks::{GpuIdentity, ensure_idle};
use crate::results::{Environment, Framework};
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_runtime::load;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The schema version of the build results.
const SCHEMA: u32 = 1;

/// The times each case is compiled and loaded.
const REPEATS: usize = 3;

/// The variable that stops the driver caching the machine code it compiles
/// PTX to, which would make every load after the first a cache read.
const CACHE_DISABLED: (&str, &str) = ("CUDA_CACHE_DISABLE", "1");

/// The suite's arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct BuildArgs {
    /// The directory the results are written to.
    #[arg(long, default_value = "bench/results/scratch")]
    pub(crate) out: PathBuf,
    /// Only the cases whose ids contain this, such as `resnet50` or `f16/b8`.
    #[arg(long)]
    pub(crate) only: Option<String>,
}

/// Every case built, as `build-ptxc.json` holds them.
#[derive(Serialize)]
struct BuildResults {
    schema: u32,
    suite: &'static str,
    framework: Framework,
    environment: Environment,
    cases: Vec<BuiltCase>,
}

/// One case: its parameters and each compile's and load's wall time.
#[derive(Serialize)]
struct BuiltCase {
    id: String,
    params: ModelParams,
    compile_seconds: Vec<f64>,
    load_seconds: Vec<f64>,
}

/// Fails unless `value`, the cache variable's, disables the driver's cache.
fn jit_cache_disabled(value: Option<&str>) -> Result<(), ModelsError> {
    if value == Some(CACHE_DISABLED.1) { Ok(()) } else { Err(ModelsError::JitCache) }
}

/// Compiles and loads every selected case `REPEATS` times and writes how
/// long each took under `args.out`.
pub(crate) fn run(args: &BuildArgs, repository: &Path) -> Result<(), ModelsError> {
    jit_cache_disabled(std::env::var(CACHE_DISABLED.0).ok().as_deref())?;
    ensure_idle()?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    let selected: Vec<ModelCase> = cases()?
        .into_iter()
        .filter(|case| args.only.as_ref().is_none_or(|only| case.id().contains(only.as_str())))
        .collect();
    let mut built = Vec::new();
    for (index, case) in selected.iter().enumerate() {
        eprintln!("[{}/{}] {}", index + 1, selected.len(), case.id());
        let mut times = BuiltCase {
            id: case.id(),
            params: case.params(),
            compile_seconds: Vec::with_capacity(REPEATS),
            load_seconds: Vec::with_capacity(REPEATS),
        };
        for _ in 0..REPEATS {
            let started = Instant::now();
            let program = compile(case, None)?;
            times.compile_seconds.push(started.elapsed().as_secs_f64());
            let started = Instant::now();
            drop(load(program, &device)?);
            times.load_seconds.push(started.elapsed().as_secs_f64());
        }
        built.push(times);
    }
    let gpu = GpuIdentity::read()?;
    let results = BuildResults {
        schema: SCHEMA,
        suite: "build",
        framework: Framework::ptxc(repository)?,
        environment: Environment { gpu: gpu.name, driver: gpu.driver },
        cases: built,
    };
    write_json(&args.out.join("build-ptxc.json"), &results)
}

#[cfg(test)]
mod tests {
    use super::{ModelsError, jit_cache_disabled};

    #[test]
    fn timing_loads_needs_the_driver_s_cache_disabled() {
        assert!(jit_cache_disabled(Some("1")).is_ok());
        for value in [None, Some("0"), Some("")] {
            assert!(matches!(jit_cache_disabled(value), Err(ModelsError::JitCache)), "{value:?}");
        }
    }
}
