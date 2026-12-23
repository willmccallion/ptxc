//! Image sets made in parts: a set too large for one run, which
//! `ptxc-baselines images --batch` writes as one input set per part, each
//! with its images' true classes (D89).

use super::{ImageSource, ReferenceError, inputs_root};
use crate::data::{DataError, Precision, baselines_command};
use crate::onnx_tests::tensors;
use ptxc_core::{Dim, HostTensor};
use ptxc_onnx::ImportOptions;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// `count` images of `source` in parts of `batch`, each part an input set of
/// its own in `part-<k>/`, with its images' classes in `label_0.pb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageParts {
    /// Where the images come from.
    pub source: ImageSource,
    /// How many images there are in all.
    pub count: Dim,
    /// How many images each part holds, which is the batch size.
    pub batch: NonZeroU64,
    /// The precision of the model they are made for.
    pub precision: Precision,
}

impl ImageParts {
    /// The set's directory name, as `ptxc-baselines` writes it.
    pub fn name(&self) -> String {
        let name = format!("{}-{}-batch{}", self.source.prefix(), self.count.get(), self.batch);
        self.precision.suffixed(&name)
    }

    /// The command that makes the set.
    pub fn command(&self) -> String {
        baselines_command(&format!(
            "images --source {} --count {} --batch {}{}",
            self.source.option(),
            self.count.get(),
            self.batch,
            self.precision.option()
        ))
    }

    /// Each part's directory, in order; all of them must exist.
    pub fn parts(&self) -> Result<Vec<PathBuf>, DataError> {
        part_directories(&self.name(), self.count.get() / self.batch, &self.command())
    }

    /// The true classes of the images in `part`, one of [`Self::parts`].
    pub fn labels(&self, part: &Path) -> Result<HostTensor, ReferenceError> {
        part_labels(part, &self.command())
    }

    /// Import options binding the target models' `batch` to a part's size.
    pub fn import_options(&self) -> ImportOptions {
        let symbolic_dims = [("batch".to_owned(), Dim::new(self.batch.get()))].into();
        ImportOptions { symbolic_dims, ..ImportOptions::default() }
    }
}

/// The true classes in `part`'s `label_0.pb`, which `command` writes.
pub(super) fn part_labels(part: &Path, command: &str) -> Result<HostTensor, ReferenceError> {
    let missing = || {
        let path = part.join("label_0.pb");
        ReferenceError::Missing(DataError::NotFetched { path, fetch: command.to_owned() })
    };
    tensors(part, "label")?.into_iter().next().ok_or_else(missing)
}

/// The first `count` parts' directories of the set `name`, `part-<k>/` in
/// order; all of them must exist, or else `command` makes them.
pub(super) fn part_directories(
    name: &str,
    count: u64,
    command: &str,
) -> Result<Vec<PathBuf>, DataError> {
    let directory = inputs_root()?.join(name);
    (0..count)
        .map(|part| {
            let path = directory.join(format!("part-{part:03}"));
            if path.is_dir() {
                Ok(path)
            } else {
                Err(DataError::NotFetched { path, fetch: command.to_owned() })
            }
        })
        .collect()
}
