//! Command-line arguments: clap derive, one subcommand per command.

use crate::commands::chat::sampler::{Temperature, TopP};
use clap::{Parser, Subcommand, ValueEnum};
use ptxc_core::Dim;
use std::num::NonZeroUsize;
use std::path::PathBuf;

/// The ptxc command.
#[derive(Debug, Parser)]
#[command(author, version, about = "ptxc: a deep-learning compiler from ONNX to PTX", long_about = None)]
pub(crate) struct Args {
    /// What to do.
    #[command(subcommand)]
    pub(crate) command: Command,
}

/// One subcommand.
#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Compile an ONNX model to a program file.
    Compile(CompileArgs),
    /// Run an ONNX model or program file on the GPU.
    Run(RunArgs),
    /// Talk with a language model on the GPU.
    Chat(ChatArgs),
    /// Time each kernel of a model on the GPU, ranked by where the time goes
    Profile(ProfileArgs),
    /// Run the ONNX backend node tests and write report.json and report.md.
    Conformance(ConformanceArgs),
    /// Run random graphs on every executor and shrink any mismatch.
    Fuzz(FuzzArgs),
    /// Write fuzz cases the reference can check as ONNX models and inputs.
    FuzzExport(FuzzExportArgs),
    /// Check exported fuzz cases against ONNX Runtime's cached outputs.
    FuzzOrt(FuzzOrtArgs),
    /// Check a target model's accuracy on real data against PyTorch's.
    CheckModel(CheckModelArgs),
    /// Check a QDQ classifier's top-1 against another calibration's.
    CheckQuantized(CheckQuantizedArgs),
    /// Autotune an ONNX model's workloads on the GPU.
    Tune(TuneArgs),
    /// Report how well each cost model ranks a model's tuning records.
    Rank(RankArgs),
    /// Quantize a float ONNX model, calibrated on the GPU, as a QDQ model.
    Quantize(QuantizeArgs),
}

/// `ptxc chat`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct ChatArgs {
    /// The ONNX model: Qwen3, or another decoder that chats as it does.
    pub(crate) model: PathBuf,
    /// The model's `tokenizer.json`.
    #[arg(long, value_name = "FILE.json")]
    pub(crate) tokenizer: PathBuf,
    /// What the model is told before the conversation.
    #[arg(long, value_name = "TEXT")]
    pub(crate) system: Option<String>,
    /// The tokens the model can hold, its reply included. The oldest messages
    /// are forgotten to make room.
    #[arg(long, value_name = "TOKENS", default_value = "4096", value_parser = parse_size)]
    pub(crate) context: Dim,
    /// Answers without thinking first.
    #[arg(long)]
    pub(crate) no_think: bool,
    /// How evenly tokens are drawn: near 0, almost always the likeliest.
    /// This and the two below default to what Qwen3 comes with.
    #[arg(long, default_value = "0.6")]
    pub(crate) temperature: Temperature,
    /// Draws only from this many of the likeliest tokens; 1 takes the
    /// likeliest each time.
    #[arg(long, value_name = "TOKENS", default_value = "20")]
    pub(crate) top_k: NonZeroUsize,
    /// Draws only from the likeliest tokens that make up this share of the
    /// probability.
    #[arg(long, value_name = "SHARE", default_value = "0.95")]
    pub(crate) top_p: TopP,
    /// Draws the same tokens each time; without it they differ.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
}

/// `ptxc quantize`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct QuantizeArgs {
    /// The float ONNX model.
    pub(crate) model: PathBuf,
    /// The calibration data: an input set, or a directory of them in
    /// `part-<k>/`, each a batch of the model's inputs.
    #[arg(
        long,
        value_name = "DIR",
        required_unless_present = "weights_only",
        required_if_eq("weights_only", "int4")
    )]
    pub(crate) calibration: Option<PathBuf>,
    /// Quantizes only the weight matrices and embeddings, to this type. Int8
    /// needs no calibration data and no GPU.
    #[arg(long, value_enum, value_name = "TYPE", conflicts_with = "method")]
    pub(crate) weights_only: Option<WeightType>,
    /// The QDQ model to write.
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// A size for a symbolic dimension, such as `batch=8`, that each
    /// calibration batch has.
    #[arg(long = "dim", value_name = "NAME=SIZE", value_parser = parse_dim)]
    pub(crate) dims: Vec<(String, Dim)>,
    /// How each activation's threshold is picked from its values.
    #[arg(long, value_enum, default_value_t = Method::Mse)]
    pub(crate) method: Method,
}

/// A type `ptxc quantize --weights-only` stores weights in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum WeightType {
    /// One scale for each output channel of a matrix or row of an embedding.
    Int8,
    /// Matrices in int4, a scale for each 32 inputs of an output channel,
    /// rounded by GPTQ for the calibration data; embeddings in int8.
    Int4,
}

impl WeightType {
    /// The type's name on the command line.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }
}

/// A calibration method `ptxc quantize` picks thresholds by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Method {
    /// The largest magnitude each activation takes.
    MinMax,
    /// The magnitude below which 99.999% of its values lie.
    Percentile,
    /// The clip whose int8 quantization loses the least information, as
    /// TensorRT's entropy calibration picks it, unless it errs more than
    /// the largest magnitude would.
    Entropy,
    /// The clip whose int8 grid is nearest the values in squared error.
    Mse,
    /// `SmoothQuant`, for language models: weight matrices in int8, and what
    /// they multiply too, each input's scale balanced against its weights'.
    /// Values that int8 holds too coarsely stay in float.
    SmoothQuant,
}

/// A way to pick an activation's threshold from its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThresholdMethod {
    MinMax,
    Percentile,
    Entropy,
    Mse,
}

impl Method {
    /// The method's name on the command line.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::MinMax => "min-max",
            Self::Percentile => "percentile",
            Self::Entropy => "entropy",
            Self::Mse => "mse",
            Self::SmoothQuant => "smooth-quant",
        }
    }

    /// How the method picks thresholds, unless it quantizes each input on a
    /// scale of its own.
    pub(crate) const fn threshold(self) -> Option<ThresholdMethod> {
        match self {
            Self::MinMax => Some(ThresholdMethod::MinMax),
            Self::Percentile => Some(ThresholdMethod::Percentile),
            Self::Entropy => Some(ThresholdMethod::Entropy),
            Self::Mse => Some(ThresholdMethod::Mse),
            Self::SmoothQuant => None,
        }
    }
}

/// `ptxc rank`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct RankArgs {
    /// The ONNX model the records were tuned for.
    pub(crate) model: PathBuf,
    /// The tuning records.
    #[arg(long, value_name = "FILE.jsonl")]
    pub(crate) tuning_db: PathBuf,
    /// A size for a symbolic dimension, such as `batch=8`.
    #[arg(long = "dim", value_name = "NAME=SIZE", value_parser = parse_dim)]
    pub(crate) dims: Vec<(String, Dim)>,
    /// Of the workloads in key order, every this many is held out of the
    /// learned model's training.
    #[arg(long, default_value_t = NonZeroUsize::MIN.saturating_add(3))]
    pub(crate) hold_out_every: NonZeroUsize,
}

/// `ptxc tune`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct TuneArgs {
    /// The ONNX model.
    pub(crate) model: PathBuf,
    /// The points measured in all.
    #[arg(long)]
    pub(crate) trials: usize,
    /// The tuning records: read to resume, every measurement appended.
    #[arg(long, value_name = "FILE.jsonl")]
    pub(crate) tuning_db: PathBuf,
    /// A size for a symbolic dimension, such as `batch=8`.
    #[arg(long = "dim", value_name = "NAME=SIZE", value_parser = parse_dim)]
    pub(crate) dims: Vec<(String, Dim)>,
    /// The points a round measures.
    #[arg(long, default_value_t = 16)]
    pub(crate) round: usize,
    /// The seed the searches derive theirs from.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,
}

/// `ptxc check-model`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct CheckModelArgs {
    /// The target model.
    #[arg(value_enum)]
    pub(crate) model: TargetModel,
    /// The precision it is exported and run in.
    #[arg(long, value_enum)]
    pub(crate) dtype: ModelPrecision,
}

/// `ptxc check-quantized`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct CheckQuantizedArgs {
    /// The classifier.
    #[arg(value_enum)]
    pub(crate) task: QuantizedTask,
    /// Its QDQ file checked, such as one `ptxc quantize` wrote.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// The QDQ file it is checked against, such as ONNX Runtime's.
    #[arg(long)]
    pub(crate) reference: PathBuf,
}

/// A classifier whose quantized files `ptxc check-quantized` compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum QuantizedTask {
    /// ResNet-50: top-1 on D25's 5,000 ImageNet validation images.
    Resnet50,
    /// BERT-base fine-tuned on SST-2: accuracy on its 872 validation sentences.
    BertSst2,
}

/// A target model whose accuracy `ptxc check-model` checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum TargetModel {
    /// ResNet-50: top-1 on D25's 5,000 ImageNet validation images.
    Resnet50,
    /// BERT-base: its outputs on 256 fixed sequences.
    BertBase,
    /// BERT-base fine-tuned on SST-2: its accuracy on SST-2's 872
    /// validation sentences.
    BertSst2,
    /// GPT-2: its perplexity on WikiText-2's test split.
    Gpt2,
    /// Qwen3-0.6B: its perplexity on WikiText-2's test split.
    Qwen3,
}

/// A precision the target models are exported in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum ModelPrecision {
    /// As trained.
    F32,
    /// Halved, as `module.half()` makes it.
    F16,
    /// In bf16, the type Qwen3 is published in.
    Bf16,
    /// In bf16 with its weights in int8, as `ptxc quantize --weights-only`
    /// makes it.
    Bf16Int8,
    /// In bf16 with its matrices in int4 and its embeddings in int8.
    Bf16Int4,
    /// In bf16 with its weights, and most of what they multiply, in int8, as
    /// `ptxc quantize --method smooth-quant` makes it.
    Bf16SmoothInt8,
}

/// `ptxc fuzz-export`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct FuzzExportArgs {
    /// The first seed tried.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,
    /// How many cases to write.
    #[arg(long, default_value_t = 1000)]
    pub(crate) cases: u64,
    /// Where the cases are written, one directory each; new or empty.
    #[arg(long, default_value = "data/fuzz-ort")]
    pub(crate) out: PathBuf,
}

/// `ptxc fuzz-ort`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct FuzzOrtArgs {
    /// The executor checked beyond the interpreters.
    #[arg(long, value_enum)]
    pub(crate) backend: Backend,
    /// The exported cases.
    #[arg(long, default_value = "data/fuzz-ort")]
    pub(crate) dir: PathBuf,
}

/// `ptxc fuzz`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct FuzzArgs {
    /// The executor checked beyond the interpreters.
    #[arg(long, value_enum)]
    pub(crate) backend: Backend,
    /// The first seed.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,
    /// How many seeds, from the first.
    #[arg(long, default_value_t = 1000)]
    pub(crate) cases: u64,
    /// Where shrunk mismatches are written.
    #[arg(long, default_value = "data/fuzz")]
    pub(crate) out: PathBuf,
}

/// `ptxc compile`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct CompileArgs {
    /// The ONNX model.
    pub(crate) model: PathBuf,
    /// The program file to write.
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// A size for a symbolic dimension, such as `batch=8`.
    #[arg(long = "dim", value_name = "NAME=SIZE", value_parser = parse_dim)]
    pub(crate) dims: Vec<(String, Dim)>,
    /// A file of tuning records, whose schedules replace the defaults of
    /// the stages they were tuned for.
    #[arg(long, value_name = "FILE.jsonl")]
    pub(crate) tuning_db: Option<PathBuf>,
}

/// `ptxc run`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct RunArgs {
    /// A program file, or an ONNX model to compile first.
    pub(crate) model: PathBuf,
    /// The inputs in order, each a serialised ONNX `TensorProto`.
    #[arg(long = "input", value_name = "FILE.pb")]
    pub(crate) inputs: Vec<PathBuf>,
    /// The directory to write `output_0.pb`, `output_1.pb`, ... to.
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,
    /// A size for a symbolic dimension, when compiling a model.
    #[arg(long = "dim", value_name = "NAME=SIZE", value_parser = parse_dim)]
    pub(crate) dims: Vec<(String, Dim)>,
    /// How the program runs.
    #[arg(long, value_enum, default_value_t = ExecutorKind::Eager)]
    pub(crate) executor: ExecutorKind,
}

/// `ptxc profile`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct ProfileArgs {
    /// A program file, or an ONNX model to compile first.
    pub(crate) model: PathBuf,
    /// The inputs in order, each a serialised ONNX `TensorProto`; zeros of
    /// each input's type and shape if none are given, as kernels take as
    /// long on any values.
    #[arg(long = "input", value_name = "FILE.pb")]
    pub(crate) inputs: Vec<PathBuf>,
    /// A size for a symbolic dimension, when compiling a model.
    #[arg(long = "dim", value_name = "NAME=SIZE", value_parser = parse_dim)]
    pub(crate) dims: Vec<(String, Dim)>,
    /// The runs each kernel's median time is taken over, after one to warm up.
    #[arg(long, default_value_t = 20)]
    pub(crate) runs: usize,
    /// The slowest kernels to list.
    #[arg(long, default_value_t = 25)]
    pub(crate) top: usize,
}

/// How `ptxc run` runs a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum ExecutorKind {
    /// Each step launched in turn.
    Eager,
    /// Every step recorded once into a CUDA graph and replayed.
    Graphed,
}

/// A dimension's size.
fn parse_size(text: &str) -> Result<Dim, String> {
    text.parse().map(Dim::new).map_err(|_| format!("`{text}` is not a size"))
}

/// `name=size`, as `--dim` takes it.
pub(crate) fn parse_dim(text: &str) -> Result<(String, Dim), String> {
    let (name, size) = text.split_once('=').ok_or_else(|| format!("`{text}` is not NAME=SIZE"))?;
    let size = parse_size(size)?;
    if name.is_empty() {
        return Err(format!("`{text}` has no name"));
    }
    Ok((name.to_owned(), size))
}

/// `ptxc conformance`'s arguments.
#[derive(Debug, clap::Args)]
pub(crate) struct ConformanceArgs {
    /// The executor that runs the tests.
    #[arg(long, value_enum)]
    pub(crate) backend: Backend,
    /// The node tests directory; by default the ones `cargo xtask fetch
    /// onnx-tests` downloads.
    #[arg(long)]
    pub(crate) tests: Option<PathBuf>,
    /// The directory report.json and report.md are written to.
    #[arg(long, default_value = ".")]
    pub(crate) out: PathBuf,
}

/// An executor that runs graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Backend {
    /// The reference interpreter.
    Interp,
    /// Compiled and run on GPU 0.
    Gpu,
}

impl Backend {
    /// The name reports use, as the command line spells it.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Interp => "interp",
            Self::Gpu => "gpu",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Method, ThresholdMethod};
    use clap::ValueEnum;

    #[test]
    fn each_method_is_named_as_the_command_line_spells_it() {
        for method in Method::value_variants() {
            let spelled = method.to_possible_value().unwrap();
            assert_eq!(method.name(), spelled.get_name());
        }
    }
    #[test]
    fn every_method_but_smooth_quant_picks_thresholds() {
        let picked = Method::value_variants().iter().map(|method| method.threshold());

        let expected = [
            Some(ThresholdMethod::MinMax),
            Some(ThresholdMethod::Percentile),
            Some(ThresholdMethod::Entropy),
            Some(ThresholdMethod::Mse),
            None,
        ];
        assert!(picked.eq(expected));
    }
}
