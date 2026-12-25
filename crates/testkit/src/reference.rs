//! Input sets and the reference outputs `ptxc-baselines` caches for them,
//! keyed by model, input set and tool version (TESTING.md).

use crate::data::{DataError, Export, Precision, baselines_command, workspace_root};
use crate::onnx_tests::{LoadError, tensors};
use ptxc_core::{Dim, HostTensor};
use ptxc_onnx::ImportOptions;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use thiserror::Error;

mod conversations;
mod parts;
mod sentences;
mod windows;

pub use conversations::Conversations;
pub use parts::ImageParts;
pub use sentences::{SENTENCE, SentenceParts};
pub use windows::{LanguageModel, TextWindows, WINDOW};

/// The seed of a random input set's generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seed(u64);

impl Seed {
    /// The seed `value`.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// The seed's value.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Where an image input set's images come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSource {
    /// ImageNetV2's matched-frequency images, evenly spaced (D35).
    ImageNetV2,
    /// The first of D25's ImageNet validation images.
    ImageNet,
}

impl ImageSource {
    /// The start of its sets' names, as `ptxc-baselines images` writes them.
    const fn prefix(self) -> &'static str {
        match self {
            Self::ImageNetV2 => "imagenetv2",
            Self::ImageNet => "imagenet-val",
        }
    }

    /// Its name as `ptxc-baselines images --source` takes it.
    const fn option(self) -> &'static str {
        match self {
            Self::ImageNetV2 => "imagenetv2",
            Self::ImageNet => "imagenet",
        }
    }
}

/// An input set `ptxc-baselines` makes, under `data/inputs/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputSet {
    /// Images preprocessed for ResNet-50, as one batch.
    Images {
        /// Where they come from.
        source: ImageSource,
        /// How many, which is the batch size.
        count: Dim,
        /// The precision of the model they are made for.
        precision: Precision,
    },
    /// Seeded random inputs that are valid for a target model.
    Random {
        /// The target model.
        model: &'static str,
        /// The batch size.
        batch: Dim,
        /// The sequence length, for models that have one.
        sequence: Dim,
        /// The generator's seed.
        seed: Seed,
    },
}

impl InputSet {
    /// The set's directory name, as `ptxc-baselines` writes it.
    pub fn name(&self) -> String {
        match self {
            Self::Images { source, count, precision } => {
                precision.suffixed(&format!("{}-{}", source.prefix(), count.get()))
            }
            Self::Random { model, batch, sequence, seed } => format!(
                "{model}-batch{}-sequence{}-seed{}",
                batch.get(),
                sequence.get(),
                seed.get()
            ),
        }
    }

    /// The command that makes the set.
    pub fn command(&self) -> String {
        match self {
            Self::Images { source, count, precision } => baselines_command(&format!(
                "images --source {} --count {}{}",
                source.option(),
                count.get(),
                precision.option()
            )),
            Self::Random { model, batch, sequence, seed } => baselines_command(&format!(
                "random --model {model} --batch {} --sequence {} --seed {}",
                batch.get(),
                sequence.get(),
                seed.get()
            )),
        }
    }

    /// Import options binding the target models' symbolic dims, `batch` and
    /// `sequence`, to the set's sizes (D3).
    pub fn import_options(&self) -> ImportOptions {
        let dims = match self {
            Self::Images { count, .. } => vec![("batch", *count)],
            Self::Random { batch, sequence, .. } => {
                vec![("batch", *batch), ("sequence", *sequence)]
            }
        };
        let symbolic_dims = dims.into_iter().map(|(name, dim)| (name.to_owned(), dim)).collect();
        ImportOptions { symbolic_dims, ..ImportOptions::default() }
    }

    /// The set's directory, which must exist.
    pub fn directory(&self) -> Result<PathBuf, DataError> {
        let path = inputs_root()?.join(self.name());
        if path.is_dir() {
            Ok(path)
        } else {
            Err(DataError::NotFetched { path, fetch: self.command() })
        }
    }
}

/// The workspace's input sets, `data/inputs/`.
fn inputs_root() -> Result<PathBuf, DataError> {
    Ok(workspace_root()?.join("data").join("inputs"))
}

/// Why reference outputs could not be read.
#[derive(Debug, Error)]
pub enum ReferenceError {
    /// A model, input set or reference is missing.
    #[error(transparent)]
    Missing(#[from] DataError),
    /// Several tool versions have cached outputs, so which to use is unclear.
    #[error("{} holds outputs from several tools: {}", .directory.display(), .found.join(", "))]
    Ambiguous {
        /// The input set's reference directory.
        directory: PathBuf,
        /// The tool directories found.
        found: Vec<String>,
    },
    /// A file could not be read.
    #[error("{}: {source}", .path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// The failure.
        source: io::Error,
    },
    /// A cached tensor could not be loaded.
    #[error(transparent)]
    Load(#[from] LoadError),
}

/// Bytes as lowercase hex.
fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|&byte| [DIGITS[usize::from(byte >> 4)], DIGITS[usize::from(byte & 0xf)]])
        .map(char::from)
        .collect()
}

/// A file's length as `u64`, which holds any `usize`.
const fn length(bytes: &[u8]) -> u64 {
    bytes.len() as u64
}

/// An input set's id: SHA-256, in hex, over each `input_k.pb` in order, its
/// length as 8 little-endian bytes and then its bytes, as `ptxc-baselines`
/// computes it.
pub fn input_set_id(directory: &Path) -> Result<String, ReferenceError> {
    let mut digest = Sha256::new();
    for k in 0.. {
        let path = directory.join(format!("input_{k}.pb"));
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound && k > 0 => break,
            Err(source) => return Err(ReferenceError::Io { path, source }),
        };
        digest.update(length(&bytes).to_le_bytes());
        digest.update(&bytes);
    }
    Ok(hex(&digest.finalize()))
}

/// The input set's tensors, in input order.
pub fn inputs(directory: &Path) -> Result<Vec<HostTensor>, ReferenceError> {
    Ok(tensors(directory, "input")?)
}

/// The tool whose cached outputs a reference is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    /// ONNX Runtime on the CPU, running the ONNX file as written.
    OnnxRuntime,
    /// PyTorch on the GPU, running the module the target model was
    /// exported from.
    PyTorch(Export),
    /// PyTorch on the GPU, running the module a language model was exported
    /// from, as the log-probability it gives each next token (D123).
    PyTorchLogProbs(Export),
    /// PyTorch on the GPU, running the module a language model was exported
    /// from, as the reply it writes greedily and the logits it takes each
    /// token by.
    PyTorchGreedy(Export),
}

impl Tool {
    /// The prefix of the tool's directories, each `<prefix><version>`.
    const fn prefix(self) -> &'static str {
        match self {
            Self::OnnxRuntime => "ort-",
            Self::PyTorch(_) => "torch-",
            Self::PyTorchLogProbs(_) => "log-probs-torch-",
            Self::PyTorchGreedy(_) => "greedy-torch-",
        }
    }

    /// The command that caches the tool's outputs for `model` on `inputs`.
    fn command(self, model: &Path, inputs: &Path) -> String {
        let (tool, model) = match self {
            Self::OnnxRuntime => ("", model.display().to_string()),
            Self::PyTorch(export) => ("--tool torch ", export.name()),
            Self::PyTorchLogProbs(export) => ("--tool torch-log-probs ", export.name()),
            Self::PyTorchGreedy(export) => ("--tool torch-greedy ", export.name()),
        };
        let inputs = inputs.display();
        baselines_command(&format!("reference {tool}--model {model} --inputs {inputs}"))
    }
}

/// `tool`'s cached outputs for `model` on the input set in `inputs`, from
/// the workspace's `data/reference/`.
pub fn reference(
    tool: Tool,
    model: &Path,
    inputs: &Path,
) -> Result<Vec<HostTensor>, ReferenceError> {
    reference_under(&reference_root()?, tool, model, inputs)
}

/// The workspace's cache of reference outputs, `data/reference/`.
pub fn reference_root() -> Result<PathBuf, ReferenceError> {
    Ok(workspace_root()?.join("data").join("reference"))
}

/// Bytes of a model file hashed at a time.
const HASHED_BLOCK: usize = 1 << 24;

/// Where the outputs for `model` on the input set in `inputs` are cached
/// under `root`, one directory per tool: `root/<model sha256>/<input set
/// id>/`.
pub fn cache_directory(
    root: &Path,
    model: &Path,
    inputs: &Path,
) -> Result<PathBuf, ReferenceError> {
    Ok(root.join(model_sha256(model)?).join(input_set_id(inputs)?))
}

/// SHA-256, in hex, over the file at `model` and then, where its weights
/// are stored apart, `<model>.data`, as `ptxc-baselines` computes it.
fn model_sha256(model: &Path) -> Result<String, ReferenceError> {
    let mut weights = model.as_os_str().to_owned();
    weights.push(".data");
    let weights = PathBuf::from(weights);
    let mut digest = Sha256::new();
    hash_file(&mut digest, model)?;
    if weights.is_file() {
        hash_file(&mut digest, &weights)?;
    }
    Ok(hex(&digest.finalize()))
}

/// Adds the bytes of the file at `path` to `digest`, a block at a time, as
/// weights can pass what is worth holding at once.
fn hash_file(digest: &mut Sha256, path: &Path) -> Result<(), ReferenceError> {
    let failed = |source| ReferenceError::Io { path: path.to_path_buf(), source };
    let file = File::open(path).map_err(failed)?;
    let mut reader = BufReader::with_capacity(HASHED_BLOCK, file);
    loop {
        let block = reader.fill_buf().map_err(failed)?;
        if block.is_empty() {
            return Ok(());
        }
        digest.update(block);
        let hashed = block.len();
        reader.consume(hashed);
    }
}

/// `tool`'s cached outputs for `model` on the input set in `inputs`, from
/// `root/<model sha256>/<input set id>/<tool>-<version>/`. Exactly one
/// version must be cached.
pub fn reference_under(
    root: &Path,
    tool: Tool,
    model: &Path,
    inputs: &Path,
) -> Result<Vec<HostTensor>, ReferenceError> {
    let directory = cache_directory(root, model, inputs)?;
    let missing = || {
        let path = directory.join(format!("{}<version>", tool.prefix()));
        ReferenceError::Missing(DataError::NotFetched { path, fetch: tool.command(model, inputs) })
    };
    let found: Vec<String> = std::fs::read_dir(&directory)
        .map_err(|_| missing())?
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(tool.prefix()))
        .collect();
    match found.as_slice() {
        [] => Err(missing()),
        [version] => Ok(tensors(&directory.join(version), "output")?),
        _ => Err(ReferenceError::Ambiguous { directory, found }),
    }
}
