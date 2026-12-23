//! SST-2's sentiment set: GLUE's validation sentences tokenized for the
//! fine-tuned BERT-base, which `ptxc-baselines sst2 --batch` writes as one
//! input set per part, each with its sentences' labels (D156).

use super::ReferenceError;
use super::parts::{part_directories, part_labels};
use crate::data::{DataError, baselines_command};
use ptxc_core::{Dim, HostTensor};
use ptxc_onnx::ImportOptions;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// The tokens each sentence is padded to.
pub const SENTENCE: Dim = Dim::new(128);

/// The sentences of SST-2's validation split.
const SENTENCES: u64 = 872;

/// SST-2's validation sentences in parts of `batch`, each part an input set
/// of its own in `part-<k>/`, with its sentences' labels in `label_0.pb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SentenceParts {
    /// How many sentences each part holds, which is the batch size.
    pub batch: NonZeroU64,
}

impl SentenceParts {
    /// The set's directory name, as `ptxc-baselines` writes it.
    pub fn name(&self) -> String {
        format!("sst2-validation-{SENTENCES}-batch{}", self.batch)
    }

    /// The command that makes the set.
    pub fn command(&self) -> String {
        baselines_command(&format!("sst2 --split validation --batch {}", self.batch))
    }

    /// Each part's directory, in order; all of them must exist.
    pub fn parts(&self) -> Result<Vec<PathBuf>, DataError> {
        part_directories(&self.name(), SENTENCES / self.batch, &self.command())
    }

    /// The sentiment of each sentence in `part`, one of [`Self::parts`]:
    /// 0 negative, 1 positive.
    pub fn labels(&self, part: &Path) -> Result<HostTensor, ReferenceError> {
        part_labels(part, &self.command())
    }

    /// Import options binding BERT's `batch` to a part's size and its
    /// `sequence` to [`SENTENCE`].
    pub fn import_options(&self) -> ImportOptions {
        let symbolic_dims =
            [("batch".to_owned(), Dim::new(self.batch.get())), ("sequence".to_owned(), SENTENCE)]
                .into();
        ImportOptions { symbolic_dims, ..ImportOptions::default() }
    }
}
