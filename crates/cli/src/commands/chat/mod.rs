//! `ptxc chat`: a conversation with a language model, on GPU 0.

mod conversation;
mod dialogue;
#[cfg(test)]
mod fixtures;
mod reply;
pub(crate) mod sampler;
mod template;
mod transcript;

use crate::args::ChatArgs;
use crate::commands::compile::imported;
use crate::ui;
use anyhow::Context;
use conversation::Conversation;
use dialogue::{Dialogue, Reading, converse};
use ptxc_compiler::Compilation;
use ptxc_core::{Dim, Rng};
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_onnx::ImportOptions;
use ptxc_runtime::Decoder;
use ptxc_tokenizer::Tokenizer;
use sampler::Sampler;
use std::hash::{BuildHasher, RandomState};
use std::io::{stderr, stdin, stdout};
use std::path::Path;
use std::process::ExitCode;
use template::{ChatMl, Thinking};

/// Answers each line of the standard input, on the standard output.
pub(crate) fn run(args: &ChatArgs) -> anyhow::Result<ExitCode> {
    ui::section("Chat");
    ui::header("Model", &args.model.display().to_string());
    let tokenizer = tokenizer(&args.tokenizer)?;
    let context = usize::try_from(args.context.get()).context("the context is too long")?;
    let mut dialogue = Dialogue {
        conversation: Conversation::new(args.system.clone(), context),
        template: ChatMl::of(&tokenizer)?,
        thinking: if args.no_think { Thinking::Skipped } else { Thinking::Allowed },
        sampler: Sampler {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            rng: Rng::new(args.seed.unwrap_or_else(|| RandomState::new().hash_one(()))),
        },
    };
    let mut model = decoder(&args.model, args.context)?;
    ui::stat("Ready", "each line is a message; Ctrl-D ends");
    converse(stdin().lock(), stderr(), |message| {
        dialogue.answer(message, stdout().lock(), |reading| {
            Ok(match reading {
                Reading::Whole(tokens) => model.read_whole(tokens)?,
                Reading::Next(token) => model.read(&[token])?,
            })
        })
    })?;
    Ok(ExitCode::SUCCESS)
}

/// The tokenizer in the `tokenizer.json` at `path`.
fn tokenizer(path: &Path) -> anyhow::Result<Tokenizer> {
    let json = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Tokenizer::from_json(&json).with_context(|| format!("reading {}", path.display()))
}

/// The language model at `path`, reading one sequence of up to `context`
/// tokens, compiled and loaded onto GPU 0.
fn decoder(path: &Path, context: Dim) -> anyhow::Result<Decoder> {
    let symbolic_dims =
        [("batch".to_owned(), Dim::new(1)), ("sequence".to_owned(), context)].into();
    let imported = imported(path, ImportOptions { symbolic_dims, ..ImportOptions::default() })?;
    let programs = imported
        .optimize()
        .and_then(Compilation::decoder_programs)
        .with_context(|| format!("compiling {}", path.display()))?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    Decoder::load(programs, context, &device).context("loading the model")
}
