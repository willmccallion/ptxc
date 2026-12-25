//! `ptxc-bench generation`: Qwen3-0.6B reading prompts and writing tokens
//! one conversation at a time, timed apart from the request to the tokens on
//! the host (BENCHMARKING.md). Each token is the likeliest, as the engines
//! ptxc is compared with are asked for.

mod requests;

use crate::clocks::{ClockError, GpuIdentity, GpuState, ensure_idle};
use crate::results::{Case, Framework, Results, ResultsError};
use ptxc_compiler::Compilation;
use ptxc_core::{DType, Dim, HostTensor, Microseconds, TensorData, TokenId, argmax};
use ptxc_cuda::{CudaError, Device, DeviceOrdinal, Driver};
use ptxc_onnx::ImportOptions;
use ptxc_runtime::Decoder;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::data::{DataError, Export, model};
use ptxc_testkit::models::{QWEN3_BF16, QWEN3_BF16_INT4, QWEN3_BF16_INT8, QWEN3_BF16_SMOOTH_INT8};
use requests::{NEW_TOKENS, PROMPTS, Reply, Request, time_requests};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

/// The models timed: Qwen3-0.6B in bf16, as the engines run it, and with
/// each kind of quantized weights ptxc makes.
const MODELS: [Export; 4] =
    [QWEN3_BF16.export, QWEN3_BF16_INT8, QWEN3_BF16_INT4, QWEN3_BF16_SMOOTH_INT8];

/// The name the results give the model, as the engines' do.
const MODEL_NAME: &str = "qwen3-0.6b";

/// The most tokens a conversation holds, the engines' `ROOM`.
const CONTEXT: Dim = Dim::new(2048 + 256 + 16);

/// Why the suite stopped.
#[derive(Debug, Error)]
pub(crate) enum GenerationError {
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error(transparent)]
    Clock(#[from] ClockError),
    #[error(transparent)]
    Results(#[from] ResultsError),
    #[error(transparent)]
    Data(#[from] DataError),
    #[error("reading {path}: {source}")]
    Model { path: String, source: std::io::Error },
    #[error("compiling the model: {0}")]
    Compile(#[from] ptxc_compiler::CompileError),
    #[error("running the model: {0}")]
    Runtime(#[from] ptxc_runtime::RuntimeError),
    #[error(transparent)]
    Target(#[from] ptxc_target::UnsupportedSm),
    #[error("the model gave logits of type {}, not bf16", .0.name())]
    LogitsType(DType),
    #[error("no token of the model's logits is the likeliest")]
    NoLikeliest,
    #[error("prompts gave other tokens the second time they were read: {}", .0.join(", "))]
    Unrepeatable(Vec<String>),
}

/// The suite's arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct GenerationArgs {
    /// The directory the results are written to.
    #[arg(long, default_value = "bench/results/scratch")]
    out: PathBuf,
    /// Only the prompts whose ids contain this, such as `bf16/` or `bf16/p128`.
    #[arg(long)]
    only: Option<String>,
}

/// A model and the length of the prompts it is timed on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PromptCase {
    export: Export,
    prompt: Dim,
}

/// A case's parameters, as its results record them.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
struct GenerationParams {
    model: &'static str,
    dtype: &'static str,
    prompt: u64,
    new: u16,
}

impl PromptCase {
    /// The id its two results start with, such as
    /// `generation/qwen3-0.6b/bf16/p128`.
    fn id(self) -> String {
        let dtype = self.export.precision.name();
        format!("generation/{MODEL_NAME}/{dtype}/p{}", self.prompt.get())
    }

    const fn params(self) -> GenerationParams {
        GenerationParams {
            model: MODEL_NAME,
            dtype: self.export.precision.name(),
            prompt: self.prompt.get(),
            new: NEW_TOKENS,
        }
    }
}

/// Runs the suite and writes ptxc's results under `args.out`, recording
/// `repository`'s commit.
pub(crate) fn run(args: &GenerationArgs, repository: &Path) -> Result<(), GenerationError> {
    ensure_idle()?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    let (mut timed, mut unrepeatable) = (Vec::new(), Vec::new());
    for export in MODELS {
        let cases = selected(export, args.only.as_deref());
        if cases.is_empty() {
            continue;
        }
        let mut decoder = decoder(export, &device)?;
        for case in cases {
            eprintln!("{}", case.id());
            match time_case(case, &mut decoder)? {
                Some(results) => timed.extend(results),
                None => unrepeatable.push(case.id()),
            }
        }
    }
    let results =
        Results::new("generation", Framework::ptxc(repository)?, GpuIdentity::read()?, timed);
    results.write(&args.out.join("generation-ptxc.json"))?;
    if unrepeatable.is_empty() { Ok(()) } else { Err(GenerationError::Unrepeatable(unrepeatable)) }
}

/// `export`'s cases whose ids contain `only`, where given.
fn selected(export: Export, only: Option<&str>) -> Vec<PromptCase> {
    PROMPTS
        .into_iter()
        .map(|prompt| PromptCase { export, prompt })
        .filter(|case| only.is_none_or(|only| case.id().contains(only)))
        .collect()
}

/// `export` compiled for one conversation and loaded onto `device`.
fn decoder(export: Export, device: &Device) -> Result<Decoder, GenerationError> {
    let path = model(export)?;
    let onnx = std::fs::read(&path)
        .map_err(|source| GenerationError::Model { path: path.display().to_string(), source })?;
    let symbolic_dims =
        [("batch".to_owned(), Dim::new(1)), ("sequence".to_owned(), CONTEXT)].into();
    let options = ImportOptions { symbolic_dims, ..ImportOptions::default() };
    let programs = Compilation::import(&onnx, &options, preset(SmVersion::SM_89)?)?
        .optimize()?
        .decoder_programs()?;
    Ok(Decoder::load(programs, CONTEXT, device)?)
}

/// `case`'s two results, reading a prompt and writing a token, or `None` if
/// a prompt gave another token the second time.
fn time_case(
    case: PromptCase,
    decoder: &mut Decoder,
) -> Result<Option<[Case<GenerationParams>; 2]>, GenerationError> {
    let timed =
        time_requests(case.prompt, |request| reply(decoder, request), || Ok(GpuState::read()?))?;
    if !timed.is_repeatable {
        return Ok(None);
    }
    let result = |kind, series| {
        let clocks = (timed.before.clone(), timed.after.clone());
        Case::new(format!("{}/{kind}", case.id()), case.params(), true, clocks, series)
    };
    Ok(Some([result("prompt", &timed.prompt)?, result("token", &timed.token)?]))
}

/// The likeliest tokens after `request`'s prompt, each read back for the one
/// after it.
fn reply(decoder: &mut Decoder, request: &Request) -> Result<Reply, GenerationError> {
    let start = Instant::now();
    let mut token = likeliest(&decoder.read_whole(&request.prompt)?)?;
    let mut tokens = vec![token];
    for _ in 1..request.new_tokens {
        token = likeliest(&decoder.read(&[token])?)?;
        tokens.push(token);
    }
    Ok(Reply { tokens, time: Microseconds::new(start.elapsed().as_secs_f64() * 1e6) })
}

/// The token of the highest of `logits`.
fn likeliest(logits: &HostTensor) -> Result<TokenId, GenerationError> {
    let TensorData::Bf16(scores) = logits.data() else {
        return Err(GenerationError::LogitsType(logits.dtype()));
    };
    argmax(scores)
        .and_then(|position| i64::try_from(position).ok())
        .map(TokenId::new)
        .ok_or(GenerationError::NoLikeliest)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{CONTEXT, GenerationError, MODELS, PromptCase, likeliest, selected};
    use crate::suites::generation::requests::{NEW_TOKENS, PROMPTS};
    use ptxc_core::float::Bf16;
    use ptxc_core::{DType, Dim, HostTensor, TokenId};
    use ptxc_testkit::models::QWEN3_BF16;

    #[test]
    fn a_case_is_named_and_described_as_the_baselines_are() {
        let case = PromptCase { export: QWEN3_BF16.export, prompt: Dim::new(128) };

        assert_eq!(case.id(), "generation/qwen3-0.6b/bf16/p128");
        let params = serde_json::to_value(case.params()).unwrap();
        let expected = serde_json::json!(
            {"model": "qwen3-0.6b", "dtype": "bf16", "prompt": 128, "new": 256}
        );
        assert_eq!(params, expected);
    }

    #[test]
    fn a_filter_picks_a_type_and_a_length_by_id() {
        let picked = |only| -> Vec<String> {
            MODELS
                .into_iter()
                .flat_map(|export| selected(export, only))
                .map(PromptCase::id)
                .collect()
        };

        assert_eq!(picked(None).len(), 12);
        assert_eq!(picked(Some("bf16/p512")), ["generation/qwen3-0.6b/bf16/p512"]);
        assert_eq!(picked(Some("smooth")).len(), 3);
        assert_eq!(picked(Some("resnet50")), Vec::<String>::new());
    }

    #[test]
    fn the_context_is_the_room_the_engines_are_given() {
        let longest = PROMPTS.map(Dim::get).into_iter().max().unwrap();

        // `generation.ROOM`.
        assert_eq!(CONTEXT.get(), longest + u64::from(NEW_TOKENS) + 16);
    }

    #[test]
    fn the_likeliest_token_is_that_of_the_highest_logit() {
        let logits = |scores: &[f32]| {
            let scores: Vec<Bf16> = scores.iter().copied().map(Bf16::from_f32).collect();
            HostTensor::vector(scores.into())
        };

        assert_eq!(likeliest(&logits(&[-1.0, 3.0, 2.0])).unwrap(), TokenId::new(1));
        let none = likeliest(&logits(&[f32::NAN]));
        assert!(matches!(none, Err(GenerationError::NoLikeliest)), "{none:?}");
        let other = likeliest(&HostTensor::vector(vec![1.0_f32].into()));
        assert!(matches!(other, Err(GenerationError::LogitsType(DType::F32))), "{other:?}");
    }
}

#[cfg(all(test, feature = "gpu"))]
mod gpu {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{GenerationArgs, run};
    use crate::suites::testing::repository;
    use crate::timing::exclusive_gpu;

    #[test]
    #[ignore = "needs the bf16 Qwen3 export"]
    fn a_prompt_and_the_tokens_after_it_are_timed_apart() {
        let _gpu = exclusive_gpu();
        let dir = tempfile::tempdir().unwrap();
        repository(dir.path());
        let args =
            GenerationArgs { out: dir.path().join("out"), only: Some("/bf16/p128".to_owned()) };

        run(&args, dir.path()).unwrap();

        let written = std::fs::read_to_string(args.out.join("generation-ptxc.json")).unwrap();
        let results: serde_json::Value = serde_json::from_str(&written).unwrap();
        let cases = results["cases"].as_array().unwrap();
        let ids: Vec<&str> = cases.iter().map(|case| case["id"].as_str().unwrap()).collect();
        let id = "generation/qwen3-0.6b/bf16/p128";
        assert_eq!(ids, [format!("{id}/prompt"), format!("{id}/token")]);
        for case in cases {
            assert_eq!(case["samples_us"].as_array().unwrap().len(), 10);
            // A token takes milliseconds: neither nothing nor its reply's time.
            let median = case["median_us"].as_f64().unwrap();
            assert!((500.0..100_000.0).contains(&median), "{case}");
        }
    }
}
