//! The language models' perplexity sets: WikiText-2's test split in windows
//! of GPT-2's context, which `ptxc-baselines wikitext` writes as one input
//! set per part (D123, D173).

use super::parts::part_directories;
use crate::data::{DataError, baselines_command};
use ptxc_core::Dim;
use ptxc_onnx::ImportOptions;
use std::num::NonZeroU64;
use std::path::PathBuf;

/// The tokens of each window: GPT-2's context.
pub const WINDOW: Dim = Dim::new(1024);

/// A language model whose tokenizer reads the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanguageModel {
    /// GPT-2 124M.
    Gpt2,
    /// Qwen3-0.6B.
    Qwen3,
}

impl LanguageModel {
    /// The target model's name, as `ptxc-baselines export` takes it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gpt2 => "gpt2",
            Self::Qwen3 => "qwen3",
        }
    }

    /// The whole windows the split fills: 287,644 of GPT-2's tokens, and
    /// 299,078 of Qwen3's.
    const fn windows(self) -> u64 {
        match self {
            Self::Gpt2 => 280,
            Self::Qwen3 => 292,
        }
    }
}

/// WikiText-2's test split in windows of [`WINDOW`] of `model`'s tokens, in
/// parts of `batch` windows, each part an input set of its own in
/// `part-<k>/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextWindows {
    /// The model that reads them.
    pub model: LanguageModel,
    /// How many windows each part holds, which is the batch size.
    pub batch: NonZeroU64,
}

impl TextWindows {
    /// The set's directory name, as `ptxc-baselines` writes it.
    pub fn name(&self) -> String {
        let reader = match self.model {
            LanguageModel::Gpt2 => String::new(),
            LanguageModel::Qwen3 => format!("{}-", self.model.name()),
        };
        format!("wikitext-2-test-{reader}window{}-batch{}", WINDOW.get(), self.batch)
    }

    /// The command that makes the set.
    pub fn command(&self) -> String {
        let (model, batch) = (self.model.name(), self.batch);
        baselines_command(&format!("wikitext --model {model} --batch {batch}"))
    }

    /// Each part's directory, in order; all of them must exist.
    pub fn parts(&self) -> Result<Vec<PathBuf>, DataError> {
        part_directories(&self.name(), self.model.windows() / self.batch, &self.command())
    }

    /// Import options binding the model's `batch` and `sequence` to a part's
    /// windows.
    pub fn import_options(&self) -> ImportOptions {
        let symbolic_dims =
            [("batch".to_owned(), Dim::new(self.batch.get())), ("sequence".to_owned(), WINDOW)]
                .into();
        ImportOptions { symbolic_dims, ..ImportOptions::default() }
    }
}
