use crate::models::{Model, external, f32_tensor, initializer, matmul, node, value_info};
use ptxc_core::{Axis, Evaluate, HostTensor, TensorData};
use ptxc_graph::ValueName;
use ptxc_interp::Interpreter;
use ptxc_onnx::{ImportOptions, import_model_proto, tensor_from_proto};
use ptxc_onnx_proto::{ModelProto, NodeProto};
use ptxc_quantize::{QuantizeError, Sites, Threshold, Thresholds, quantized_model};

/// Every activation of `model` with the threshold `magnitude`.
pub(crate) fn thresholds(model: &ModelProto, magnitude: f32) -> Thresholds {
    let threshold = Threshold::new(magnitude).unwrap();
    let sites = Sites::of(model).unwrap();
    sites.activations().iter().map(|name| (name.clone(), threshold)).collect()
}

/// `model` quantized with every activation's threshold 127, a scale of one.
pub(crate) fn quantize_with_unit_thresholds(model: &ModelProto) -> ModelProto {
    quantize(model, &thresholds(model, 127.0)).unwrap()
}

fn quantize(model: &ModelProto, thresholds: &Thresholds) -> Result<ModelProto, QuantizeError> {
    quantized_model(model, &Sites::of(model).unwrap(), thresholds, None)
}

fn nodes(model: &ModelProto) -> &[NodeProto] {
    &model.graph.as_ref().unwrap().node
}

fn node_writing<'m>(model: &'m ModelProto, output: &str) -> &'m NodeProto {
    nodes(model).iter().find(|node| node.output == [output]).unwrap()
}

/// The initializer `name` of `model`.
pub(crate) fn initializer_of(model: &ModelProto, name: &str) -> Option<HostTensor> {
    let graph = model.graph.as_ref().unwrap();
    let proto = graph.initializer.iter().find(|tensor| tensor.name.as_deref() == Some(name))?;
    Some(tensor_from_proto(proto, None).unwrap())
}

/// The axis of the `DequantizeLinear` of `tensor`'s quantized values, if
/// it has one.
pub(crate) fn dequantize_axis(model: &ModelProto, tensor: &str) -> Option<Axis> {
    let dequantize = node_writing(model, &format!("{tensor}_dequantized"));
    let axis =
        dequantize.attribute.iter().find(|attribute| attribute.name.as_deref() == Some("axis"))?;
    Some(Axis::new(usize::try_from(axis.i.unwrap()).unwrap()))
}

fn op_types(model: &ModelProto) -> Vec<&str> {
    nodes(model).iter().map(|node| node.op_type.as_deref().unwrap()).collect()
}

#[test]
fn each_pair_runs_just_after_its_tensor_is_computed() {
    let quantized = quantize_with_unit_thresholds(&matmul());

    assert_eq!(
        op_types(&quantized),
        [
            "DequantizeLinear",
            "Relu",
            "QuantizeLinear",
            "DequantizeLinear",
            "MatMul",
            "QuantizeLinear",
            "DequantizeLinear"
        ]
    );
    assert_eq!(node_writing(&quantized, "y_unquantized").input, ["r_dequantized", "w_dequantized"]);
}

#[test]
fn each_added_node_is_named_after_its_output() {
    let quantized = quantize_with_unit_thresholds(&matmul());

    for added in nodes(&quantized).iter().filter(|node| {
        node.op_type.as_deref() != Some("Relu") && node.op_type.as_deref() != Some("MatMul")
    }) {
        assert_eq!(added.name.as_ref(), added.output.first(), "{added:?}");
    }
}

#[test]
fn a_quantized_graph_output_keeps_its_name() {
    let quantized = quantize_with_unit_thresholds(&matmul());

    let dequantize = node_writing(&quantized, "y");

    assert_eq!(dequantize.op_type.as_deref(), Some("DequantizeLinear"));
    assert_eq!(node_writing(&quantized, "y_quantized").input[0], "y_unquantized");
}

#[test]
fn every_reader_of_a_quantized_tensor_reads_its_dequantized_values() {
    let model = Model {
        inputs: vec![value_info("x", &[2, 2])],
        nodes: vec![
            node("Relu", &["x"], "r"),
            node("MatMul", &["r", "w"], "p"),
            node("Add", &["p", "r"], "z"),
        ],
        initializers: vec![initializer("w", &[2, 2], vec![1.0; 4])],
        outputs: vec![value_info("z", &[2, 2])],
    };

    let quantized = quantize_with_unit_thresholds(&model.proto());

    assert_eq!(node_writing(&quantized, "z").input, ["p_dequantized", "r_dequantized"]);
}

#[test]
fn quantized_weights_replace_the_float_ones() {
    let quantized = quantize_with_unit_thresholds(&matmul());

    assert!(initializer_of(&quantized, "w").is_none());
    assert!(initializer_of(&quantized, "w_quantized").is_some());
    assert_eq!(dequantize_axis(&quantized, "w"), Some(Axis::new(1)));
    assert_eq!(dequantize_axis(&quantized, "r"), None);
}

#[test]
fn the_quantized_model_computes_on_the_grids() {
    let model = Model {
        inputs: vec![value_info("x", &[1, 3])],
        nodes: vec![node("Relu", &["x"], "r"), node("MatMul", &["r", "w"], "y")],
        initializers: vec![initializer("w", &[3, 2], vec![127.0, 254.0, -63.5, 2.0, 1.0, -5.0])],
        outputs: vec![value_info("y", &[1, 2])],
    }
    .proto();
    let quantized = quantize(&model, &thresholds(&model, 254.0)).unwrap();
    let graph = import_model_proto(&quantized, &ImportOptions::default()).unwrap();

    let inputs = [f32_tensor(&[1, 3], vec![2.8, 5.2, -3.0])];
    let outputs = Interpreter::new(&graph).evaluate(&inputs).unwrap();

    // On scale 2, r rounds to [2, 6, 0]; w's columns, on scales 1 and 2,
    // to [127, -64, 1] and [254, 2, -4]; y = [254 - 384, 508 + 12], which
    // its own grid of scale 2 holds only up to 254.
    let TensorData::F32(y) = outputs[0].data() else { panic!("y is f32") };
    assert_eq!(y, &[-130.0, 254.0]);
}

#[test]
fn an_activation_without_a_threshold_is_rejected() {
    let model = matmul();

    let error = quantize(&model, &Thresholds::new()).unwrap_err();

    assert!(matches!(error, QuantizeError::Uncalibrated(_)), "{error}");
}

#[test]
fn a_name_the_model_already_uses_is_rejected() {
    let model = Model {
        inputs: vec![value_info("x", &[2, 3])],
        nodes: vec![
            node("Relu", &["x"], "r"),
            node("MatMul", &["r", "w"], "y"),
            node("Neg", &["y"], "r_scale"),
        ],
        initializers: vec![initializer("w", &[3, 2], vec![1.0; 6])],
        outputs: vec![value_info("r_scale", &[2, 2])],
    }
    .proto();

    let error = quantize(&model, &thresholds(&model, 1.0)).unwrap_err();

    assert!(matches!(error, QuantizeError::NameTaken(ref name) if name == "r_scale"), "{error}");
}

#[test]
fn an_activation_scale_is_its_threshold_over_127() {
    let model = matmul();
    let thresholds: Thresholds = Sites::of(&model)
        .unwrap()
        .activations()
        .iter()
        .map(|name| (name.clone(), Threshold::new(12.7).unwrap()))
        .collect();

    let quantized = quantize(&model, &thresholds).unwrap();

    let TensorData::F32(scale) = initializer_of(&quantized, "r_scale").unwrap().into_parts().1
    else {
        panic!("scales are f32")
    };
    assert_eq!(scale, [0.1]);
    assert!(thresholds.contains_key(&ValueName::new("y".to_owned())));
}

#[test]
fn constants_kept_in_files_are_read_into_the_quantized_model() {
    let dir = tempfile::tempdir().unwrap();
    let model = Model {
        inputs: vec![value_info("x", &[1, 2])],
        nodes: vec![
            node("Relu", &["x"], "r"),
            node("MatMul", &["r", "w"], "p"),
            node("Add", &["p", "b"], "y"),
        ],
        initializers: vec![
            external(initializer("w", &[2, 2], vec![127.0, 1.0, 1.0, 127.0]), dir.path()),
            external(initializer("b", &[2], vec![3.0, -4.0]), dir.path()),
        ],
        outputs: vec![value_info("y", &[1, 2])],
    }
    .proto();
    let sites = Sites::of(&model).unwrap();

    let quantized =
        quantized_model(&model, &sites, &thresholds(&model, 127.0), Some(dir.path())).unwrap();

    let TensorData::F32(bias) = initializer_of(&quantized, "b").unwrap().into_parts().1 else {
        panic!("the bias stays in f32")
    };
    assert_eq!(bias, [3.0, -4.0]);
}
