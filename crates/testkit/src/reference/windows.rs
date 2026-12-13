//! GPT-2's perplexity set: WikiText-2's test split in windows of GPT-2's
//! context, which `ptxc-baselines wikitext --batch` writes as one input set
//! per part (D123).

use super::parts::part_directories;
use crate::data::{DataError, baselines_command};
use ptxc_core::Dim;
use ptxc_onnx::ImportOptions;
use std::num::NonZeroU64;
use std::path::PathBuf;

/// The tokens of each window: GPT-2's context.
pub const WINDOW: Dim = Dim::new(1024);

/// The whole windows the split's 287,644 tokens fill.
const WINDOWS: u64 = 280;

/// WikiText-2's test split in windows of [`WINDOW`] tokens, in parts of
/// `batch` windows, each part an input set of its own in `part-<k>/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextWindows {
    /// How many windows each part holds, which is the batch size.
    pub batch: NonZeroU64,
}

impl TextWindows {
    /// The set's directory name, as `ptxc-baselines` writes it.
    pub fn name(&self) -> String {
        format!("wikitext-2-test-window{}-batch{}", WINDOW.get(), self.batch)
    }

    /// The command that makes the set.
    pub fn command(&self) -> String {
        baselines_command(&format!("wikitext --batch {}", self.batch))
    }

    /// Each part's directory, in order; all of them must exist.
    pub fn parts(&self) -> Result<Vec<PathBuf>, DataError> {
        part_directories(&self.name(), WINDOWS / self.batch, &self.command())
    }

    /// Import options binding GPT-2's `batch` and `sequence` to a part's
    /// windows.
    pub fn import_options(&self) -> ImportOptions {
        let symbolic_dims =
            [("batch".to_owned(), Dim::new(self.batch.get())), ("sequence".to_owned(), WINDOW)]
                .into();
        ImportOptions { symbolic_dims, ..ImportOptions::default() }
    }
}
