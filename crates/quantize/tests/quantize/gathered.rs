use crate::models::{Model, f32_tensor, initializer, node, value_info};
use crate::weights::f32s;
use ptxc_core::float::Bf16;
use ptxc_core::{Dim, Evaluate, HostTensor, Idx, Shape, TensorData};
use ptxc_graph::{Graph, GraphBuilder, GraphOutputIndex, Layout, TensorType, ValueId, ValueName};
use ptxc_interp::Interpreter;
use ptxc_onnx_proto::NodeProto;
use ptxc_quantize::{
    InputPeaks, QuantizeError, RoundingErrors, ValuePeaks, input_grids, multiplied_values,
    output_moments, output_peaks, output_rounding_errors,
};

/// What the output that `add_output` adds gives for `x`, by a graph that
/// returns `x` first and it under the name it is given.
fn output_of(
    x: &HostTensor,
    add_output: impl FnOnce(&mut Graph, ValueId, ValueName) -> Result<(), QuantizeError>,
) -> Result<HostTensor, QuantizeError> {
    let mut builder = GraphBuilder::new();
    let input = builder.add_input(TensorType::new(x.dtype(), x.shape().clone(), Layout::RowMajor));
    let mut graph = builder.finish(vec![input]).unwrap();
    let name = ValueName::new("x_gathered".to_owned());
    add_output(&mut graph, input, name.clone())?;
    assert_eq!(graph.output_name(GraphOutputIndex::new(1)), Some(&name));
    let [returned, gathered] =
        Interpreter::new(&graph).evaluate(std::slice::from_ref(x)).unwrap().try_into().unwrap();
    assert_eq!(returned.data().to_le_bytes(), x.data().to_le_bytes());
    Ok(gathered)
}

fn moments_of(x: &HostTensor) -> Result<HostTensor, QuantizeError> {
    output_of(x, output_moments)
}

/// The errors of `x`, of two inputs, on the grid of scales 1 and a half.
fn errors_of(x: &HostTensor) -> Result<HostTensor, QuantizeError> {
    let w = initializer("w", &[2, 1], vec![1.0, 1.0]);
    let model = Model {
        inputs: vec![value_info("x", &[1, 2])],
        nodes: vec![node("MatMul", &["x", "w"], "y")],
        initializers: vec![w],
        outputs: vec![value_info("y", &[1, 1])],
    }
    .proto();
    // The second's factor is half the first's, whose input reaches furthest.
    let second = 127.0 * 0.5_f32.powf(1.25);
    let peaks = InputPeaks::new(f32_tensor(&[2], vec![127.0, second])).unwrap();
    let peaks = ValuePeaks::from([(ValueName::new("x".to_owned()), peaks)]);
    let grids = input_grids(&model, &peaks, None).unwrap();
    let grid = grids.values().next().unwrap();
    output_of(x, |graph, value, name| output_rounding_errors(graph, (value, grid), name))
}

/// The values whose moments a model of `nodes`, which read `x` and the
/// constant matrices `v` and `w`, needs.
fn values_of(nodes: Vec<NodeProto>) -> Vec<String> {
    let model = Model {
        inputs: vec![value_info("x", &[2, 2])],
        nodes,
        initializers: vec![
            initializer("w", &[2, 2], vec![1.0; 4]),
            initializer("v", &[2, 2], vec![1.0; 4]),
        ],
        outputs: vec![value_info("y", &[2, 2])],
    }
    .proto();
    multiplied_values(&model).unwrap().iter().map(|name| name.as_str().to_owned()).collect()
}

fn assert_close(gathered: HostTensor, expected: &[f32]) {
    let gathered = f32s(gathered);
    let is_close = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-6;
    assert_eq!(gathered.len(), expected.len());
    assert!(gathered.iter().zip(expected).all(is_close), "{gathered:?}");
}

#[test]
fn every_input_counts_over_its_own_length() {
    let x = f32_tensor(&[2, 2], vec![3.0, 4.0, 0.0, 1000.0]);

    let moments = moments_of(&x).unwrap();

    assert_eq!(moments.shape().dims(), [Dim::new(2), Dim::new(2)]);
    assert_close(moments, &[0.36, 0.48, 0.48, 1.64]);
}

#[test]
fn inputs_are_the_last_axis_whatever_the_batch() {
    for batch in [&[][..], &[1], &[1, 1]] {
        let x = f32_tensor(&[batch, &[2]].concat(), vec![3.0, 4.0]);

        assert_close(moments_of(&x).unwrap(), &[0.36, 0.48, 0.48, 0.64]);
    }
    let x = f32_tensor(&[2, 2, 1], vec![1.0, -2.0, 3.0, -4.0]);
    assert_close(moments_of(&x).unwrap(), &[4.0]);
}

#[test]
fn an_input_of_zeros_counts_for_nothing() {
    let x = f32_tensor(&[2, 2], vec![0.0, 0.0, 3.0, 4.0]);

    assert_close(moments_of(&x).unwrap(), &[0.36, 0.48, 0.48, 0.64]);
}

#[test]
fn moments_of_bf16_values_are_f32() {
    let shape = Shape::new(vec![Dim::new(1), Dim::new(2)]).unwrap();
    let x = TensorData::Bf16([3.0, 4.0].map(Bf16::from_f32).to_vec());

    let moments = moments_of(&HostTensor::new(shape, x).unwrap()).unwrap();

    assert_close(moments, &[0.36, 0.48, 0.48, 0.64]);
}

#[test]
fn a_scalar_has_no_moments() {
    let scalar = HostTensor::new(Shape::scalar(), TensorData::F32(vec![1.0])).unwrap();

    assert!(matches!(moments_of(&scalar), Err(QuantizeError::NoInputs)));
}

#[test]
fn moments_are_needed_of_each_value_a_product_s_matrix_multiplies_once() {
    let nodes = vec![
        node("MatMul", &["x", "w"], "p"),
        node("MatMul", &["x", "v"], "q"),
        node("MatMul", &["p", "w"], "r"),
        node("Add", &["q", "r"], "y"),
    ];

    assert_eq!(values_of(nodes), ["x", "p"]);
}

#[test]
fn an_embedding_needs_no_moments() {
    let nodes = vec![
        node("Gather", &["w", "i"], "e"),
        node("MatMul", &["e", "w"], "p"),
        node("MatMul", &["x", "v"], "y"),
    ];

    assert_eq!(values_of(nodes), ["x"]);
}

#[test]
fn an_input_s_peak_is_its_largest_magnitude_in_any_row() {
    let x = f32_tensor(&[2, 2, 2], vec![1.0, -2.0, -7.0, 0.5, 3.0, 1.0, 0.0, 0.0]);

    let peaks = output_of(&x, output_peaks).unwrap();

    assert_eq!(peaks.shape().dims(), [Dim::new(2)]);
    assert_close(peaks, &[7.0, 2.0]);
}

#[test]
fn peaks_of_bf16_values_are_f32() {
    let shape = Shape::new(vec![Dim::new(1), Dim::new(2)]).unwrap();
    let x = TensorData::Bf16([-3.0, 4.0].map(Bf16::from_f32).to_vec());

    let peaks = output_of(&HostTensor::new(shape, x).unwrap(), output_peaks).unwrap();

    assert_close(peaks, &[3.0, 4.0]);
}

/// Rows of 3 and 4 steps exactly; 0.25 of a step off 4; and past the grid,
/// which ends at 127 steps.
#[test]
fn a_row_s_error_is_how_far_it_is_rounded_over_how_long_it_is_in_steps() {
    let x = f32_tensor(&[1, 3, 2], vec![3.0, 2.0, 4.25, 0.0, 254.0, 0.0]);

    let errors = errors_of(&x).unwrap();

    assert_eq!(errors.shape().dims(), [Dim::new(3)]);
    let of = |missed: f32, length: f32| (missed / length).powi(2);
    assert_close(errors, &[0.0, of(0.25, 4.25), of(127.0, 254.0)]);
}

#[test]
fn a_row_of_zeros_has_no_error() {
    let x = f32_tensor(&[1, 2], vec![0.0; 2]);

    assert_close(errors_of(&x).unwrap(), &[0.0]);
}

fn rounding_errors(errors: &[f32]) -> RoundingErrors {
    RoundingErrors::new(HostTensor::vector(TensorData::F32(errors.to_vec()))).unwrap()
}

#[test]
fn int8_holds_a_value_whose_rows_lose_little_on_average() {
    assert!(rounding_errors(&[0.0029, 0.0]).are_tolerable());
    assert!(!rounding_errors(&[0.0031, 0.0]).are_tolerable());
}

#[test]
fn the_rows_of_every_batch_count_alike() {
    let mut errors = rounding_errors(&[0.004]);

    errors.extend(&rounding_errors(&[0.0, 0.0])).unwrap();

    assert!(errors.are_tolerable());
    errors.extend(&rounding_errors(&[0.004])).unwrap();
    assert!(!errors.are_tolerable());
}

#[test]
fn rounding_errors_are_finite_floats() {
    for refused in [TensorData::F32(vec![f32::NAN]), TensorData::I64(vec![0])] {
        let errors = RoundingErrors::new(HostTensor::vector(refused));

        assert!(matches!(errors, Err(QuantizeError::RoundingErrors)));
    }
}
