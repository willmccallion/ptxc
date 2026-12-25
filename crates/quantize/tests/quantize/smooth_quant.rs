use crate::models::{Model, f32_tensor, initializer, node, value_info, with_int};
use crate::qdq::initializer_of;
use crate::weights::{f32s, int8s};
use prost::Message;
use ptxc_core::float::Bf16;
use ptxc_core::{DType, Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::ValueName;
use ptxc_interp::Interpreter;
use ptxc_onnx::{ImportOptions, import_model_proto, tensor_to_proto};
use ptxc_onnx_proto::{ModelProto, NodeProto, TensorProto};
use ptxc_quantize::{
    InputGrids, InputPeaks, QuantizeError, ValuePeaks, WeightGrids, input_grids, smoothable_values,
    smoothed_model, weights_only_model,
};

/// `nodes`, which read `x` of `[1, 2]` and constant `matrices`, and write `y`
/// of `[1, columns]`.
fn reading(matrices: Vec<TensorProto>, nodes: Vec<NodeProto>, columns: i64) -> ModelProto {
    Model {
        inputs: vec![value_info("x", &[1, 2])],
        nodes,
        initializers: matrices,
        outputs: vec![value_info("y", &[1, columns])],
    }
    .proto()
}

/// `y = x · w`, the two inputs' weights `1` and `32`.
fn product() -> ModelProto {
    let w = initializer("w", &[2, 1], vec![1.0, -32.0]);
    reading(vec![w], vec![node("MatMul", &["x", "w"], "y")], 1)
}

fn name(value: &str) -> ValueName {
    ValueName::new(value.to_owned())
}

fn peaks(value: &str, magnitudes: &[f32]) -> ValuePeaks {
    let count = u64::try_from(magnitudes.len()).unwrap();
    let magnitudes = InputPeaks::new(f32_tensor(&[count], magnitudes.to_vec())).unwrap();
    ValuePeaks::from([(name(value), magnitudes)])
}

/// `model` with `x`, whose inputs reach `magnitudes`, in int8 for products.
fn smoothed(model: &ModelProto, magnitudes: &[f32]) -> ModelProto {
    let grids = input_grids(model, &peaks("x", magnitudes), None).unwrap();
    smoothed_model(model, &grids, None).unwrap()
}

fn floats_of(model: &ModelProto, name: &str) -> Vec<f32> {
    f32s(initializer_of(model, name).unwrap())
}

/// The first output of `model` for `x`.
fn evaluate(model: &ModelProto, x: &[f32]) -> Vec<f32> {
    let graph = import_model_proto(model, &ImportOptions::default()).unwrap();
    let x = f32_tensor(&[1, 2], x.to_vec());
    f32s(Interpreter::new(&graph).evaluate(&[x]).unwrap().remove(0))
}

fn assert_close(found: &[f32], expected: &[f32]) {
    let is_close = |(a, b): (&f32, &f32)| (a - b).abs() <= 1e-5 * b.abs();
    assert_eq!(found.len(), expected.len());
    assert!(found.iter().zip(expected).all(is_close), "{found:?} for {expected:?}");
}

/// The node of `model` that writes `output`.
fn writer<'m>(model: &'m ModelProto, output: &str) -> &'m NodeProto {
    let nodes = &model.graph.as_ref().unwrap().node;
    nodes.iter().find(|node| node.output == [output]).unwrap()
}

/// Factors of `32^0.8 / 1^0.2 = 16` and `1^0.8 / 32^0.2 = 1/2` leave both
/// inputs reaching 2 and both weights 16.
#[test]
fn each_input_gives_its_weights_most_of_its_range() {
    let quantized = smoothed(&product(), &[32.0, 1.0]);

    assert_close(&floats_of(&quantized, "x_scale"), &[32.0 / 127.0, 1.0 / 127.0]);
    assert_close(&floats_of(&quantized, "x_smoothed_scale"), &[2.0 / 127.0]);
    assert_close(&floats_of(&quantized, "w_scale"), &[16.0 / 127.0]);
    assert_eq!(int8s(initializer_of(&quantized, "w_quantized").unwrap()), [127, -127]);
}

#[test]
fn a_product_reads_its_input_rounded_on_each_inputs_scale_and_read_back_on_one() {
    let quantized = smoothed(&product(), &[32.0, 1.0]);

    let quantize = writer(&quantized, "x_quantized");
    assert_eq!(quantize.op_type(), "QuantizeLinear");
    assert_eq!(quantize.input, ["x", "x_scale", "x_zero_point"]);
    let axes: Vec<_> = quantize.attribute.iter().map(|a| (a.name(), a.i())).collect();
    assert_eq!(axes, [("axis", -1)]);
    let read_back = writer(&quantized, "x_dequantized");
    assert_eq!(read_back.op_type(), "DequantizeLinear");
    assert_eq!(read_back.input, ["x_quantized", "x_smoothed_scale", "x_smoothed_zero_point"]);
    assert_eq!(writer(&quantized, "y").input, ["x_dequantized", "w_dequantized"]);
    let zeros = |name| int8s(initializer_of(&quantized, name).unwrap());
    assert_eq!(zeros("x_zero_point"), [0, 0]);
    assert_eq!(zeros("x_smoothed_zero_point"), [0]);
    let scale = initializer_of(&quantized, "x_smoothed_scale").unwrap();
    assert_eq!(scale.shape().rank().get(), 0);
}

#[test]
fn an_input_far_smaller_than_another_still_counts() {
    let w = initializer("w", &[2, 1], vec![0.001, 100.0]);
    let model = reading(vec![w], vec![node("MatMul", &["x", "w"], "y")], 1);

    let quantized = smoothed(&model, &[1000.0, 0.01]);

    // On one scale for both, 0.01 rounds to 0 beside 1000, leaving 1.
    let found = evaluate(&quantized, &[1000.0, 0.01])[0];
    assert!((found - 2.0).abs() < 0.02, "{found}");
}

#[test]
fn a_matrix_stored_with_its_inputs_innermost_is_balanced_along_them() {
    let stored = initializer("w", &[1, 2], vec![1.0, -32.0]);
    let nodes = vec![node("Transpose", &["w"], "t"), node("MatMul", &["x", "t"], "y")];
    let model = reading(vec![stored], nodes, 1);

    let quantized = smoothed(&model, &[32.0, 1.0]);

    assert_eq!(int8s(initializer_of(&quantized, "w_quantized").unwrap()), [127, -127]);
    assert_close(&evaluate(&quantized, &[32.0, 1.0]), &evaluate(&product(), &[32.0, 1.0]));
}

#[test]
fn matrices_of_several_channels_are_balanced_input_by_input() {
    let w = initializer("w", &[2, 3], vec![1.0, 0.45, 0.2, 8.0, 32.0, 16.0]);
    let model = reading(vec![w], vec![node("MatMul", &["x", "w"], "y")], 3);

    let quantized = smoothed(&model, &[32.0, 1.0]);

    // The first input's weights are multiplied by 16 and the second's halved.
    let expected = [16.0, 16.0, 8.0].map(|largest: f32| largest / 127.0);
    assert_close(&floats_of(&quantized, "w_scale"), &expected);
    let levels = int8s(initializer_of(&quantized, "w_quantized").unwrap());
    assert_eq!(levels, [127, 57, 51, 32, 127, 127]);
}

#[test]
fn matrices_that_multiply_one_value_share_its_grid() {
    let matrices = vec![
        initializer("v", &[2, 1], vec![1.0, 0.5]),
        initializer("w", &[2, 1], vec![0.25, 32.0]),
    ];
    let nodes = vec![
        node("MatMul", &["x", "v"], "p"),
        node("MatMul", &["x", "w"], "q"),
        node("Add", &["p", "q"], "y"),
    ];
    let model = reading(matrices, nodes, 1);

    let quantized = smoothed(&model, &[32.0, 1.0]);

    assert_close(&floats_of(&quantized, "x_scale"), &[32.0 / 127.0, 1.0 / 127.0]);
    assert_eq!(writer(&quantized, "p").input[0], "x_dequantized");
    assert_eq!(writer(&quantized, "q").input[0], "x_dequantized");
    let graph = quantized.graph.as_ref().unwrap();
    let quantizes = graph.node.iter().filter(|node| node.op_type() == "QuantizeLinear");
    assert_eq!(quantizes.count(), 1);
    assert_eq!(graph.initializer.iter().filter(|tensor| tensor.name() == "x_scale").count(), 1);
}

#[test]
fn each_value_has_a_grid_of_its_own() {
    let matrices =
        vec![initializer("v", &[2, 2], vec![1.0; 4]), initializer("w", &[2, 1], vec![1.0, 32.0])];
    let nodes = vec![node("MatMul", &["x", "v"], "p"), node("MatMul", &["p", "w"], "y")];
    let model = reading(matrices, nodes, 1);
    let mut both = peaks("x", &[1.0, 1.0]);
    both.extend(peaks("p", &[32.0, 1.0]));

    let quantized =
        smoothed_model(&model, &input_grids(&model, &both, None).unwrap(), None).unwrap();

    assert_close(&floats_of(&quantized, "x_scale"), &[1.0 / 127.0; 2]);
    assert_close(&floats_of(&quantized, "p_scale"), &[32.0 / 127.0, 1.0 / 127.0]);
    assert_eq!(writer(&quantized, "y").input[0], "p_dequantized");
}

#[test]
fn only_products_by_balanced_weights_read_the_value_in_int8() {
    let nodes = vec![
        node("MatMul", &["x", "w"], "p"),
        node("Relu", &["x"], "r"),
        node("Reshape", &["r", "s"], "c"),
        node("MatMul", &["x", "c"], "q"),
        node("Add", &["p", "q"], "y"),
    ];
    let shape = tensor_to_proto(&HostTensor::vector(TensorData::I64(vec![2, 1])), "s").unwrap();
    let w = initializer("w", &[2, 1], vec![1.0, 32.0]);
    let model = reading(vec![w, shape], nodes, 1);

    let quantized = smoothed(&model, &[32.0, 1.0]);

    assert_eq!(writer(&quantized, "p").input[0], "x_dequantized");
    assert_eq!(writer(&quantized, "r").input[0], "x");
    assert_eq!(writer(&quantized, "q").input[0], "x");
}

#[test]
fn a_value_without_a_grid_stays_in_float_beside_int8_weights() {
    let quantized = smoothed_model(&product(), &InputGrids::new(), None).unwrap();

    let weights_only = weights_only_model(&product(), WeightGrids::Int8, None).unwrap();
    assert_eq!(quantized.encode_to_vec(), weights_only.encode_to_vec());
}

/// The smoothable values of a model of `nodes`, which read `x` and constant
/// `[2, 2]` matrices `v` and `w`.
fn smoothable(nodes: Vec<NodeProto>) -> Vec<String> {
    let matrix = |name| initializer(name, &[2, 2], vec![1.0; 4]);
    let model = reading(vec![matrix("v"), matrix("w")], nodes, 2);
    let values = smoothable_values(&model).unwrap();
    values.iter().map(|value| value.as_str().to_owned()).collect()
}

#[test]
fn values_are_smoothable_once_however_many_matrices_multiply_them() {
    let nodes = vec![
        node("MatMul", &["x", "w"], "p"),
        node("MatMul", &["x", "v"], "q"),
        node("Add", &["p", "q"], "y"),
    ];

    assert_eq!(smoothable(nodes), ["x"]);
}

#[test]
fn values_that_share_a_matrix_are_not_smoothable() {
    let nodes = vec![
        node("MatMul", &["x", "w"], "p"),
        node("MatMul", &["p", "w"], "q"),
        node("MatMul", &["q", "v"], "y"),
    ];

    assert_eq!(smoothable(nodes), ["q"]);
}

#[test]
fn a_value_multiplied_by_an_embedding_is_not_smoothable() {
    let nodes = vec![
        with_int(node("Gather", &["w", "i"], "e"), "axis", 0),
        node("Transpose", &["w"], "t"),
        node("MatMul", &["x", "t"], "p"),
        node("MatMul", &["p", "v"], "y"),
    ];

    assert_eq!(smoothable(nodes), ["p"]);
}

#[test]
fn a_bf16_model_s_grids_are_in_bf16_and_clip_nothing() {
    let shape = Shape::new(vec![Dim::new(2), Dim::new(1)]).unwrap();
    let w = TensorData::Bf16([1.0, -32.0].map(Bf16::from_f32).to_vec());
    let mut model = product();
    let w = tensor_to_proto(&HostTensor::new(shape, w).unwrap(), "w").unwrap();
    model.graph.as_mut().unwrap().initializer = vec![w];

    let quantized = smoothed(&model, &[32.0, 1.0]);

    let scales = |name: &str| {
        let tensor = initializer_of(&quantized, name).unwrap();
        let TensorData::Bf16(scales) = tensor.data() else { panic!("{:?}", tensor.dtype()) };
        scales.iter().map(|scale| scale.to_f32()).collect::<Vec<_>>()
    };
    let own = scales("x_scale");
    assert!(own[0] * 127.0 >= 32.0 && own[1] * 127.0 >= 1.0, "{own:?}");
    assert!(own[0] * 127.0 < 32.5 && own[1] * 127.0 < 1.02, "{own:?}");
    let read_back = scales("x_smoothed_scale")[0];
    let ratios = own.iter().map(|scale| scale / read_back);
    let weights = [1.0, 32.0].iter().zip(ratios).map(|(weight, ratio)| weight * ratio);
    let largest = weights.fold(0.0, f32::max);
    assert!(scales("w_scale")[0] * 127.0 >= largest, "{largest}");
}

#[test]
fn inputs_that_were_always_zero_have_a_grid() {
    let quantized = smoothed(&product(), &[0.0, 0.0]);

    let scales = floats_of(&quantized, "x_scale");
    assert!(scales.iter().all(|scale| scale.is_normal() && *scale > 0.0), "{scales:?}");
    assert_eq!(evaluate(&quantized, &[0.0, 0.0]), [0.0]);
}

#[test]
fn peaks_must_be_there_with_one_for_each_input() {
    let unseen = input_grids(&product(), &ValuePeaks::new(), None).unwrap_err();
    let extra = input_grids(&product(), &peaks("x", &[1.0; 3]), None).unwrap_err();

    assert!(matches!(&unseen, QuantizeError::UnseenInputs(x) if x.as_str() == "x"), "{unseen}");
    assert!(matches!(extra, QuantizeError::Peaks), "{extra}");
}

#[test]
fn peaks_are_a_vector_of_finite_magnitudes() {
    let refused = [
        f32_tensor(&[1, 2], vec![1.0; 2]),
        f32_tensor(&[2], vec![1.0, -1.0]),
        f32_tensor(&[2], vec![1.0, f32::INFINITY]),
        HostTensor::vector(TensorData::I64(vec![1, 2])),
    ];

    for peaks in refused {
        let shown = format!("{peaks:?}");
        assert!(matches!(InputPeaks::new(peaks), Err(QuantizeError::Peaks)), "{shown}");
    }
}

#[test]
fn peaks_of_two_batches_are_the_larger_of_each() {
    let of = |magnitudes: &[f32]| InputPeaks::new(f32_tensor(&[2], magnitudes.to_vec())).unwrap();
    let mut together = of(&[1.0, 4.0]);

    together.raise(&of(&[3.0, 2.0])).unwrap();

    assert_eq!(together, of(&[3.0, 4.0]));
    let three = InputPeaks::new(f32_tensor(&[3], vec![1.0; 3])).unwrap();
    assert!(matches!(together.raise(&three), Err(QuantizeError::Peaks)));
}

#[test]
fn a_model_whose_opset_reads_back_one_scale_only_is_refused() {
    let mut model = product();
    model.opset_import[0].version = Some(12);
    let grids = input_grids(&model, &peaks("x", &[32.0, 1.0]), None).unwrap();

    let error = smoothed_model(&model, &grids, None).unwrap_err();

    assert!(
        matches!(error, QuantizeError::Opset { opset: 12, needed: 13, weights: DType::F32, .. }),
        "{error}"
    );
}
