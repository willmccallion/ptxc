use crate::models::{Model, f32_tensor, initializer, node, value_info};
use crate::weights::f32s;
use ptxc_core::float::Bf16;
use ptxc_core::{Dim, Evaluate, HostTensor, Idx, Shape, TensorData};
use ptxc_graph::{GraphBuilder, GraphOutputIndex, Layout, TensorType, ValueName};
use ptxc_interp::Interpreter;
use ptxc_onnx_proto::NodeProto;
use ptxc_quantize::{QuantizeError, multiplied_values, output_moments};

/// The moments of `x`, gathered by a graph that returns it first and them
/// under the name they are given.
fn gathered(x: &HostTensor) -> Result<HostTensor, QuantizeError> {
    let mut builder = GraphBuilder::new();
    let input = builder.add_input(TensorType::new(x.dtype(), x.shape().clone(), Layout::RowMajor));
    let mut graph = builder.finish(vec![input]).unwrap();
    let name = ValueName::new("x_moments".to_owned());
    output_moments(&mut graph, input, name.clone())?;
    assert_eq!(graph.output_name(GraphOutputIndex::new(1)), Some(&name));
    let [returned, moments] =
        Interpreter::new(&graph).evaluate(std::slice::from_ref(x)).unwrap().try_into().unwrap();
    assert_eq!(returned.data().to_le_bytes(), x.data().to_le_bytes());
    Ok(moments)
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

fn assert_close(moments: HostTensor, expected: &[f32]) {
    let moments = f32s(moments);
    let is_close = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-6;
    assert_eq!(moments.len(), expected.len());
    assert!(moments.iter().zip(expected).all(is_close), "{moments:?}");
}

#[test]
fn every_input_counts_over_its_own_length() {
    let x = f32_tensor(&[2, 2], vec![3.0, 4.0, 0.0, 1000.0]);

    let moments = gathered(&x).unwrap();

    assert_eq!(moments.shape().dims(), [Dim::new(2), Dim::new(2)]);
    assert_close(moments, &[0.36, 0.48, 0.48, 1.64]);
}

#[test]
fn inputs_are_the_last_axis_whatever_the_batch() {
    for batch in [&[][..], &[1], &[1, 1]] {
        let x = f32_tensor(&[batch, &[2]].concat(), vec![3.0, 4.0]);

        assert_close(gathered(&x).unwrap(), &[0.36, 0.48, 0.48, 0.64]);
    }
    let x = f32_tensor(&[2, 2, 1], vec![1.0, -2.0, 3.0, -4.0]);
    assert_close(gathered(&x).unwrap(), &[4.0]);
}

#[test]
fn an_input_of_zeros_counts_for_nothing() {
    let x = f32_tensor(&[2, 2], vec![0.0, 0.0, 3.0, 4.0]);

    assert_close(gathered(&x).unwrap(), &[0.36, 0.48, 0.48, 0.64]);
}

#[test]
fn moments_of_bf16_values_are_f32() {
    let shape = Shape::new(vec![Dim::new(1), Dim::new(2)]).unwrap();
    let x = TensorData::Bf16([3.0, 4.0].map(Bf16::from_f32).to_vec());

    let moments = gathered(&HostTensor::new(shape, x).unwrap()).unwrap();

    assert_close(moments, &[0.36, 0.48, 0.48, 0.64]);
}

#[test]
fn a_scalar_has_no_moments() {
    let scalar = HostTensor::new(Shape::scalar(), TensorData::F32(vec![1.0])).unwrap();

    assert!(matches!(gathered(&scalar), Err(QuantizeError::Moments)));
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
