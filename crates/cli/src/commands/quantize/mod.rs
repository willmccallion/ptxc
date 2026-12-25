//! `ptxc quantize`: a float model's activations observed on GPU 0 over the
//! calibration batches, and the QDQ model their thresholds give (D153), or
//! the model with only its weights quantized, which takes neither (D170).

mod calibrate;
mod observe;

use crate::args::{QuantizeArgs, WeightType};
use crate::ui;
use anyhow::Context;
use calibrate::calibrate;
use observe::Observer;
use prost::Message;
use ptxc_onnx::ImportOptions;
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::{Sites, WeightGrids, quantized_model, weights_only_model};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Quantizes `args.model` into `args.out`, its weights alone or calibrated
/// on `args.calibration`.
pub(crate) fn run(args: &QuantizeArgs) -> anyhow::Result<ExitCode> {
    ui::section("Quantize");
    ui::header("Model", &args.model.display().to_string());
    let model = read_model(&args.model)?;
    let quantized = match (args.weights_only, &args.calibration) {
        (Some(weight_type), _) => weights_only(args, &model, weight_type),
        (None, Some(calibration)) => calibrated(args, &model, calibration),
        (None, None) => anyhow::bail!("give --calibration or --weights-only"),
    }
    .with_context(|| format!("quantizing {}", args.model.display()))?;
    std::fs::write(&args.out, quantized.encode_to_vec())
        .with_context(|| format!("writing {}", args.out.display()))?;
    ui::stat("Written", &args.out.display().to_string());
    Ok(ExitCode::SUCCESS)
}

fn weights_only(
    args: &QuantizeArgs,
    model: &ModelProto,
    weight_type: WeightType,
) -> anyhow::Result<ModelProto> {
    let quantized = match weight_type {
        WeightType::Int8 => weights_only_model(model, WeightGrids::Int8, args.model.parent())?,
    };
    ui::stat("Weights only", weight_type.name());
    Ok(quantized)
}

/// `model` with its activations' thresholds taken from the input sets in
/// `calibration`.
fn calibrated(
    args: &QuantizeArgs,
    model: &ModelProto,
    calibration: &Path,
) -> anyhow::Result<ModelProto> {
    let sites = Sites::of(model)?;
    let options = import_options(args);
    let batches = calibration_batches(calibration)?;
    let observer = Observer::new(model, &sites, &options)?;
    let thresholds = calibrate(&observer, &batches, args.method)?;
    let quantized = quantized_model(model, &sites, &thresholds, options.model_dir.as_deref())?;
    ui::stat("Method", args.method.name());
    ui::stat("Calibration batches", &batches.len().to_string());
    ui::stat("Activations", &thresholds.len().to_string());
    Ok(quantized)
}

/// How the model is imported: its symbolic dimensions sized by
/// `args.dims`, its external data read from beside it.
fn import_options(args: &QuantizeArgs) -> ImportOptions {
    ImportOptions {
        symbolic_dims: args.dims.iter().cloned().collect(),
        model_dir: args.model.parent().map(Path::to_path_buf),
        ..ImportOptions::default()
    }
}

fn read_model(path: &Path) -> anyhow::Result<ModelProto> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ModelProto::decode(bytes.as_slice()).with_context(|| format!("decoding {}", path.display()))
}

/// The input sets in `directory`: itself if it holds one, else its
/// `part-<k>/` directories in order.
fn calibration_batches(directory: &Path) -> anyhow::Result<Vec<PathBuf>> {
    if directory.join("input_0.pb").is_file() {
        return Ok(vec![directory.to_path_buf()]);
    }
    let listing = || format!("reading {}", directory.display());
    let mut parts = Vec::new();
    for entry in std::fs::read_dir(directory).with_context(listing)? {
        let path = entry.with_context(listing)?.path();
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("part-"))
        {
            parts.push(path);
        }
    }
    parts.sort();
    anyhow::ensure!(!parts.is_empty(), "{} holds no input set", directory.display());
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::import_options;
    use crate::args::{Method, QuantizeArgs};
    use ptxc_core::Dim;
    use std::path::{Path, PathBuf};

    #[test]
    fn the_model_is_imported_with_its_dims_and_its_directory() {
        let args = QuantizeArgs {
            model: PathBuf::from("models/mlp/model.onnx"),
            calibration: Some(PathBuf::from("calibration")),
            weights_only: None,
            out: PathBuf::from("out.onnx"),
            dims: vec![("batch".to_owned(), Dim::new(8))],
            method: Method::MinMax,
        };

        let options = import_options(&args);

        assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(8)));
        assert_eq!(options.model_dir.as_deref(), Some(Path::new("models/mlp")));
    }
}
