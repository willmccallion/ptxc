//! Locates downloaded data and cached reference outputs.

use ptxc_onnx_proto::ONNX_TAG;
use std::io;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Why the data directory or a part of it was not found.
#[derive(Debug, Error)]
pub enum DataError {
    /// No directory above the current one holds the workspace's `Cargo.toml`.
    #[error("no workspace root above {}", .from.display())]
    NoWorkspace {
        /// Where the search started.
        from: PathBuf,
    },
    /// The data has not been fetched or made.
    #[error("{} does not exist; run `{fetch}`", .path.display())]
    NotFetched {
        /// The missing file or directory.
        path: PathBuf,
        /// The command that makes it.
        fetch: String,
    },
    /// The current directory could not be read.
    #[error("reading the current directory: {0}")]
    Io(#[from] io::Error),
}

/// The workspace root: the nearest directory, from the current one up,
/// whose `Cargo.toml` declares `[workspace]`.
pub fn workspace_root() -> Result<PathBuf, DataError> {
    let from = std::env::current_dir()?;
    from.ancestors()
        .find(|dir| {
            std::fs::read_to_string(dir.join("Cargo.toml"))
                .is_ok_and(|text| is_workspace_manifest(&text))
        })
        .map(Path::to_path_buf)
        .ok_or(DataError::NoWorkspace { from })
}

fn is_workspace_manifest(text: &str) -> bool {
    text.lines().any(|line| line.trim() == "[workspace]")
}

/// The ONNX backend node tests at the pinned tag, which
/// `cargo xtask fetch onnx-tests` downloads.
pub fn onnx_node_tests() -> Result<PathBuf, DataError> {
    let path = workspace_root()?.join("data").join("onnx").join(ONNX_TAG).join("node");
    if path.is_dir() {
        Ok(path)
    } else {
        Err(DataError::NotFetched { path, fetch: "cargo xtask fetch onnx-tests".to_owned() })
    }
}

/// The baselines command that makes data: `uv run --project baselines
/// ptxc-baselines <arguments>`.
pub(crate) fn baselines_command(arguments: &str) -> String {
    format!("uv run --project baselines ptxc-baselines {arguments}")
}

/// The element type a target model is made in.
///
/// An export's weights, float inputs and float outputs, and its input
/// sets, are all of it; a QDQ model quantizes the f32 export to it, its
/// inputs and outputs staying f32 (D120); a weights-only model stores the
/// export's matrices in int8 (D170) or int4 (D176) and computes in the
/// export's type, as does one that multiplies int8 by int8 (D182).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The model as trained.
    F32,
    /// The model halved, as `module.half()` makes it.
    F16,
    /// The model converted to bf16, as `module.to(torch.bfloat16)` does.
    Bf16,
    /// The f32 export quantized to int8 QDQ.
    Int8,
    /// The f32 export quantized to FP8 E4M3 QDQ.
    Fp8,
    /// The f32 export with its weights in int8.
    F32Int8,
    /// The bf16 export with its weights in int8.
    Bf16Int8,
    /// The bf16 export with its matrices in int4 and its embeddings in int8.
    Bf16Int4,
    /// The bf16 export with its weights, and most of what they multiply, in
    /// int8.
    Bf16SmoothInt8,
}

const INT8_WEIGHTS: &str = "--weights-only int8";

/// How `ptxc quantize` is asked for int4 weights: rounded for windows of
/// WikiText-2's training split, none of them text a model is scored on. Only
/// a language model has them.
const INT4_WEIGHTS: &str = "--weights-only int4 --calibration data/inputs/wikitext-2-train-qwen3-window1024-128-batch1 --dim batch=1 --dim sequence=1024";

/// How it is asked for int8 products, on grids for the same windows.
const SMOOTH_INT8: &str = "--method smooth-quant --calibration data/inputs/wikitext-2-train-qwen3-window1024-128-batch1 --dim batch=1 --dim sequence=1024";

/// What makes a model of a precision.
enum Maker {
    /// `ptxc-baselines export`.
    Export,
    /// `ptxc-baselines quantize`.
    Quantize,
    /// `ptxc quantize` with `options`, from the export in `float`.
    Ptxc { float: Precision, options: &'static str },
}

impl Precision {
    /// The name `ptxc-baselines` gives the precision.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::F32Int8 => "f32-int8",
            Self::Bf16Int8 => "bf16-int8",
            Self::Bf16Int4 => "bf16-int4",
            Self::Bf16SmoothInt8 => "bf16-smooth-int8",
        }
    }

    /// `name` for a model or input set in this precision, as
    /// `ptxc-baselines` writes it: as it is in f32, suffixed otherwise.
    pub fn suffixed(self, name: &str) -> String {
        match self {
            Self::F32 => name.to_owned(),
            _ => format!("{name}-{}", self.name()),
        }
    }

    /// `ptxc-baselines`' option for the precision; none for f32, its default.
    pub(crate) fn option(self) -> String {
        match self {
            Self::F32 => String::new(),
            _ => format!(" --dtype {}", self.name()),
        }
    }

    /// What makes a model of this precision.
    const fn maker(self) -> Maker {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => Maker::Export,
            Self::Int8 | Self::Fp8 => Maker::Quantize,
            Self::F32Int8 => Maker::Ptxc { float: Self::F32, options: INT8_WEIGHTS },
            Self::Bf16Int8 => Maker::Ptxc { float: Self::Bf16, options: INT8_WEIGHTS },
            Self::Bf16Int4 => Maker::Ptxc { float: Self::Bf16, options: INT4_WEIGHTS },
            Self::Bf16SmoothInt8 => Maker::Ptxc { float: Self::Bf16, options: SMOOTH_INT8 },
        }
    }
}

/// A target model exported in a precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Export {
    /// The target model, as `ptxc-baselines export --model` names it.
    pub model: &'static str,
    /// The precision it is exported in.
    pub precision: Precision,
}

impl Export {
    /// The name it is exported under, such as `resnet50-f16`.
    pub fn name(self) -> String {
        self.precision.suffixed(self.model)
    }

    /// The float export it is made from, whose module PyTorch runs: itself,
    /// unless it is quantized.
    #[must_use]
    pub const fn float(self) -> Self {
        let precision = match self.precision.maker() {
            Maker::Export => self.precision,
            Maker::Quantize => Precision::F32,
            Maker::Ptxc { float, .. } => float,
        };
        Self { precision, ..self }
    }

    /// The command that makes it.
    pub fn command(self) -> String {
        let by = |verb| {
            baselines_command(&format!("{verb} --model {}{}", self.model, self.precision.option()))
        };
        match self.precision.maker() {
            Maker::Export => by("export"),
            Maker::Quantize => by("quantize"),
            Maker::Ptxc { float, options } => format!(
                "cargo run --release -p ptxc-cli -- quantize data/models/{}/model.onnx \
                 {options} -o data/models/{}/model.onnx",
                float.suffixed(self.model),
                self.name()
            ),
        }
    }
}

/// An exported target model's ONNX file, which `ptxc-baselines export`
/// writes.
pub fn model(export: Export) -> Result<PathBuf, DataError> {
    let path = workspace_root()?.join("data").join("models").join(export.name()).join("model.onnx");
    if path.is_file() {
        Ok(path)
    } else {
        Err(DataError::NotFetched { path, fetch: export.command() })
    }
}

#[cfg(test)]
mod tests {
    use super::is_workspace_manifest;

    #[test]
    fn only_a_workspace_section_marks_the_root() {
        assert!(is_workspace_manifest("[package]\nname = \"x\"\n\n[workspace]\nmembers = []\n"));
        assert!(!is_workspace_manifest("[package]\nname = \"x\"\n[workspace.dependencies]\n"));
        assert!(!is_workspace_manifest("[package]\nworkspace = \"..\"\n"));
    }
}
