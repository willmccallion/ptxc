//! `ptxc quantize`: a float model's activations observed on GPU 0 over the
//! calibration batches, and the QDQ model their thresholds give (D153).

mod observe;

use crate::args::QuantizeArgs;
use crate::ui;
use anyhow::Context;
use observe::Observer;
use prost::Message;
use ptxc_onnx::ImportOptions;
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::{Calibrator, MinMax, Sites, Thresholds, quantized_model};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Quantizes `args.model`, calibrated on `args.calibration`, into `args.out`.
pub(crate) fn run(args: &QuantizeArgs) -> anyhow::Result<ExitCode> {
    ui::section("Quantize");
    ui::header("Model", &args.model.display().to_string());
    let model = read_model(&args.model)?;
    let sites =
        Sites::of(&model).with_context(|| format!("quantizing {}", args.model.display()))?;
    let options = import_options(args);
    let batches = calibration_batches(&args.calibration)?;
    let observer = Observer::new(&model, &sites, &options)?;
    let thresholds = calibrate(&observer, &batches)?;
    let quantized = quantized_model(&model, &sites, &thresholds, options.model_dir.as_deref())
        .with_context(|| format!("quantizing {}", args.model.display()))?;
    std::fs::write(&args.out, quantized.encode_to_vec())
        .with_context(|| format!("writing {}", args.out.display()))?;
    ui::stat("Calibration batches", &batches.len().to_string());
    ui::stat("Activations", &thresholds.len().to_string());
    ui::stat("Written", &args.out.display().to_string());
    Ok(ExitCode::SUCCESS)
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

/// Each observed activation's min-max threshold over every batch.
fn calibrate(observer: &Observer, batches: &[PathBuf]) -> anyhow::Result<Thresholds> {
    let mut calibrators = vec![MinMax::default(); observer.activations().len()];
    for batch in batches {
        let inputs = ptxc_testkit::reference::inputs(batch)
            .with_context(|| format!("reading {}", batch.display()))?;
        observer.observe(&inputs, &mut calibrators)?;
    }
    observer
        .activations()
        .iter()
        .zip(&calibrators)
        .map(|(name, calibrator)| {
            let threshold = calibrator
                .threshold()
                .with_context(|| format!("{} took non-finite values", name.as_str()))?;
            Ok((name.clone(), threshold))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::import_options;
    use crate::args::QuantizeArgs;
    use ptxc_core::Dim;
    use std::path::{Path, PathBuf};

    #[test]
    fn the_model_is_imported_with_its_dims_and_its_directory() {
        let args = QuantizeArgs {
            model: PathBuf::from("models/mlp/model.onnx"),
            calibration: PathBuf::from("calibration"),
            out: PathBuf::from("out.onnx"),
            dims: vec![("batch".to_owned(), Dim::new(8))],
        };

        let options = import_options(&args);

        assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(8)));
        assert_eq!(options.model_dir.as_deref(), Some(Path::new("models/mlp")));
    }
}
