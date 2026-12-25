//! `ptxc quantize`: a float model's activations observed on GPU 0 over the
//! calibration batches, and the QDQ model their thresholds give (D153); the
//! model with its weight matrices and what they multiply in int8 (D182); or
//! with only its weights quantized, to int8, which needs no batches (D170),
//! or to int4, rounded for what they multiply in the batches (D176).

mod calibrate;
mod gathering;
mod observe;
mod smooth;

use crate::args::{QuantizeArgs, ThresholdMethod, WeightType};
use crate::ui;
use anyhow::{Context, bail, ensure};
use calibrate::calibrate;
use gathering::Gathering;
use observe::{Observer, load_on_gpu};
use prost::Message;
use ptxc_core::Evaluate;
use ptxc_graph::{Graph, ValueName};
use ptxc_onnx::ImportOptions;
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::{
    InputMoments, Sites, WeightGrids, multiplied_values, output_moments, quantized_model,
    weights_only_model,
};
use smooth::smooth_quantized;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Quantizes `args.model` into `args.out`, its weights alone or calibrated
/// on `args.calibration`.
pub(crate) fn run(args: &QuantizeArgs) -> anyhow::Result<ExitCode> {
    ui::section("Quantize");
    ui::header("Model", &args.model.display().to_string());
    let model = read_model(&args.model)?;
    let quantized = match (args.weights_only, &args.calibration, args.method.threshold()) {
        (Some(WeightType::Int8), None, _) => int8_weights(args, &model),
        (Some(WeightType::Int4), Some(calibration), _) => {
            int4_weights(args, &model, calibration, load_on_gpu)
        }
        (None, Some(calibration), Some(method)) => calibrated(args, &model, calibration, method),
        (None, Some(calibration), None) => smooth_quantized(args, &model, calibration, load_on_gpu),
        (Some(WeightType::Int8), Some(_), _) => {
            bail!("--calibration cannot be used with --weights-only int8")
        }
        (Some(WeightType::Int4) | None, None, _) => bail!("--calibration is required"),
    }
    .with_context(|| format!("quantizing {}", args.model.display()))?;
    std::fs::write(&args.out, quantized.encode_to_vec())
        .with_context(|| format!("writing {}", args.out.display()))?;
    ui::stat("Written", &args.out.display().to_string());
    Ok(ExitCode::SUCCESS)
}

fn int8_weights(args: &QuantizeArgs, model: &ModelProto) -> anyhow::Result<ModelProto> {
    ensure!(args.dims.is_empty(), "--dim cannot be used with --weights-only int8");
    let quantized = weights_only_model(model, WeightGrids::Int8, args.model.parent())?;
    ui::stat("Weights only", WeightType::Int8.name());
    Ok(quantized)
}

/// `model` with its weights in int4, rounded for the values they multiply in
/// the input sets in `calibration`, which an executor from `load` computes.
fn int4_weights<E>(
    args: &QuantizeArgs,
    model: &ModelProto,
    calibration: &Path,
    load: impl FnOnce(Graph) -> anyhow::Result<E>,
) -> anyhow::Result<ModelProto>
where
    E: Evaluate<Error: Send + Sync + 'static>,
{
    let batches = calibration_batches(calibration)?;
    let multiplied = multiplied_values(model)?;
    let moments =
        Gathering::of((model, &import_options(args)), multiplied, |graph, value, name| {
            output_moments(graph, value, ValueName::new(format!("{}_moments", name.as_str())))
        })?
        .run(load, &batches, (InputMoments::new, InputMoments::add))?;
    let quantized = weights_only_model(model, WeightGrids::Int4(&moments), args.model.parent())?;
    ui::stat("Weights only", WeightType::Int4.name());
    ui::stat("Calibration batches", &batches.len().to_string());
    Ok(quantized)
}

/// `model` with its activations' thresholds taken from the input sets in
/// `calibration`.
fn calibrated(
    args: &QuantizeArgs,
    model: &ModelProto,
    calibration: &Path,
    method: ThresholdMethod,
) -> anyhow::Result<ModelProto> {
    let sites = Sites::of(model)?;
    let options = import_options(args);
    let batches = calibration_batches(calibration)?;
    let observer = Observer::new(model, &sites, &options)?;
    let thresholds = calibrate(&observer, &batches, method)?;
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
    ensure!(!parts.is_empty(), "{} holds no input set", directory.display());
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::observe::compile;
    use super::{import_options, int4_weights, smooth_quantized};
    use crate::args::{Method, QuantizeArgs, WeightType};
    use prost::Message;
    use ptxc_core::{Dim, Evaluate, HostTensor, Shape, TensorData};
    use ptxc_graph::{Graph, ValueName};
    use ptxc_interp::{InterpError, Interpreter};
    use ptxc_onnx::{tensor_to_bytes, tensor_to_proto};
    use ptxc_onnx_proto::tensor_shape_proto::{Dimension, dimension::Value as Extent};
    use ptxc_onnx_proto::type_proto::{Tensor, Value};
    use ptxc_onnx_proto::{
        GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto, TypeProto,
        ValueInfoProto,
    };
    use ptxc_quantize::{
        InputMoments, InputPeaks, WeightGrids, input_grids, smoothed_model, weights_only_model,
    };
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    /// A graph the interpreter runs in place of the GPU.
    struct Interpreted(Graph);

    impl Interpreted {
        /// `graph`, which must compile for the GPU too.
        fn load(graph: Graph) -> anyhow::Result<Self> {
            let _program = compile(graph.clone())?;
            Ok(Self(graph))
        }
    }

    impl Evaluate for Interpreted {
        type Error = InterpError;

        fn evaluate(&mut self, inputs: &[HostTensor]) -> Result<Vec<HostTensor>, InterpError> {
            Interpreter::new(&self.0).evaluate(inputs)
        }
    }

    fn matrix(rows: u64, columns: u64, values: Vec<f32>) -> HostTensor {
        let shape = Shape::new(vec![Dim::new(rows), Dim::new(columns)]).unwrap();
        HostTensor::new(shape, TensorData::F32(values)).unwrap()
    }

    fn info(name: &str, columns: i64) -> ValueInfoProto {
        let extents = [Extent::DimParam("batch".to_owned()), Extent::DimValue(columns)];
        let dim = extents.map(|value| Dimension { value: Some(value), ..Dimension::default() });
        let shape = Some(TensorShapeProto { dim: dim.to_vec() });
        let tensor = Value::TensorType(Tensor { elem_type: Some(1), shape });
        ValueInfoProto {
            name: Some(name.to_owned()),
            r#type: Some(TypeProto { value: Some(tensor), ..TypeProto::default() }),
            ..ValueInfoProto::default()
        }
    }

    /// `y = x w` for `x` of `[batch, 4]`.
    fn product() -> ModelProto {
        let weights = matrix(4, 1, vec![7.0, 0.4, 0.4, 0.4]);
        let node = NodeProto {
            op_type: Some("MatMul".to_owned()),
            input: vec!["x".to_owned(), "w".to_owned()],
            output: vec!["y".to_owned()],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            input: vec![info("x", 4)],
            initializer: vec![tensor_to_proto(&weights, "w").unwrap()],
            output: vec![info("y", 1)],
            ..GraphProto::default()
        };
        ModelProto {
            ir_version: Some(10),
            opset_import: vec![OperatorSetIdProto { domain: None, version: Some(21) }],
            graph: Some(graph),
            ..ModelProto::default()
        }
    }

    /// The input sets `rows`, a part each, in a new directory.
    fn calibration(rows: &[[f32; 4]]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (part, x) in rows.iter().enumerate() {
            let part = dir.path().join(format!("part-{part}"));
            std::fs::create_dir(&part).unwrap();
            let x = matrix(1, 4, x.to_vec());
            std::fs::write(part.join("input_0.pb"), tensor_to_bytes(&x, "x").unwrap()).unwrap();
        }
        dir
    }

    fn int4_args(batch: u64) -> QuantizeArgs {
        QuantizeArgs {
            model: PathBuf::from("product.onnx"),
            calibration: Some(PathBuf::from("calibration")),
            weights_only: Some(WeightType::Int4),
            out: PathBuf::from("out.onnx"),
            dims: vec![("batch".to_owned(), Dim::new(batch))],
            method: Method::Mse,
        }
    }

    #[test]
    fn int4_weights_are_rounded_for_what_they_multiply_in_every_batch() {
        let dir = calibration(&[[2.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 3.0]]);

        let quantized =
            int4_weights(&int4_args(1), &product(), dir.path(), Interpreted::load).unwrap();

        // Each row over its own length has two elements of the root of a half.
        let half = f32::sqrt(0.5) * f32::sqrt(0.5);
        let sums = [[half, half, 0.0, 0.0], [0.0, 0.0, half, half]];
        let sums = matrix(4, 4, [sums[0], sums[0], sums[1], sums[1]].concat());
        let moments =
            HashMap::from([(ValueName::new("x".to_owned()), InputMoments::new(sums).unwrap())]);
        let expected = weights_only_model(&product(), WeightGrids::Int4(&moments), None).unwrap();
        assert_eq!(quantized.encode_to_vec(), expected.encode_to_vec());
    }

    /// `product()` quantized by `SmoothQuant` for `rows`.
    fn smooth(rows: &[[f32; 4]]) -> ModelProto {
        let args = QuantizeArgs { weights_only: None, method: Method::SmoothQuant, ..int4_args(1) };
        let calibration = calibration(rows);
        smooth_quantized(&args, &product(), calibration.path(), Interpreted::load).unwrap()
    }

    /// `product()` in int8 for inputs that reach `peaks`.
    fn smoothed_for(peaks: [f32; 4]) -> ModelProto {
        let peaks = HostTensor::vector(TensorData::F32(peaks.to_vec()));
        let peaks =
            HashMap::from([(ValueName::new("x".to_owned()), InputPeaks::new(peaks).unwrap())]);
        let grids = input_grids(&product(), &peaks, None).unwrap();
        smoothed_model(&product(), &grids, None).unwrap()
    }

    #[test]
    fn inputs_are_smoothed_for_the_most_they_reach_in_any_batch() {
        let quantized = smooth(&[[2.0, -1.0, 0.0, 4.0], [-1.0, 3.0, 5.0, 4.0]]);

        let expected = smoothed_for([2.0, 3.0, 5.0, 4.0]);
        assert_eq!(quantized.encode_to_vec(), expected.encode_to_vec());
    }

    #[test]
    fn an_input_that_int8_rounds_away_in_most_batches_stays_in_float() {
        let small = [0.001; 4];

        let quantized = smooth(&[[1000.0; 4], small, small]);

        let expected = weights_only_model(&product(), WeightGrids::Int8, None).unwrap();
        assert_eq!(quantized.encode_to_vec(), expected.encode_to_vec());
    }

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
