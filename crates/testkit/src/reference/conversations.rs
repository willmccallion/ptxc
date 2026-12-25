//! The conversations a chat model's greedy replies are checked on, which
//! `ptxc-baselines conversations` writes as one input set each, up to where
//! the model replies.

use super::LanguageModel;
use super::parts::part_directories;
use crate::data::{DataError, baselines_command};
use std::path::PathBuf;

/// How many conversations there are.
const CONVERSATIONS: u64 = 8;

/// The conversations in `model`'s tokens, each in `part-<k>/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conversations {
    /// The model that replies.
    pub model: LanguageModel,
}

impl Conversations {
    /// The set's directory name, as `ptxc-baselines` writes it.
    pub fn name(&self) -> String {
        format!("conversations-{}", self.model.name())
    }

    /// The command that makes the set.
    pub fn command(&self) -> String {
        baselines_command(&format!("conversations --model {}", self.model.name()))
    }

    /// Each conversation's directory, in order; all of them must exist.
    pub fn parts(&self) -> Result<Vec<PathBuf>, DataError> {
        part_directories(&self.name(), CONVERSATIONS, &self.command())
    }
}
