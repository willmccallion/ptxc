use crate::models::{Model, initializer, matmul, node, value_info, with_int};
use ptxc_core::{Dim, HostTensor, Shape, TensorData};
use ptxc_graph::ValueName;
use ptxc_onnx_proto::attribute_proto::AttributeType;
use ptxc_onnx_proto::{AttributeProto, ModelProto};
use ptxc_quantize::{QuantizeError, Sites};

fn names(sites: &Sites) -> Vec<&str> {
    sites.activations().iter().map(ValueName::as_str).collect()
}

#[test]
fn a_product_quantizes_its_activation_input_and_its_output() {
    let sites = Sites::of(&matmul()).unwrap();

    assert_eq!(names(&sites), ["r", "y"]);
}

#[test]
fn a_convolution_of_a_graph_input_stays_in_float_and_later_ones_quantize() {
    let model = Model {
        inputs: vec![value_info("image", &[1, 1, 3, 3])],
        nodes: vec![
            node("Conv", &["image", "stem"], "a"),
            node("Relu", &["a"], "r"),
            node("Conv", &["r", "w"], "y"),
        ],
        initializers: vec![
            initializer("stem", &[1, 1, 1, 1], vec![1.0]),
            initializer("w", &[1, 1, 1, 1], vec![1.0]),
        ],
        outputs: vec![value_info("y", &[1, 1, 3, 3])],
    };

    let sites = Sites::of(&model.proto()).unwrap();

    assert_eq!(names(&sites), ["r", "y"]);
}

#[test]
fn a_product_of_two_activations_quantizes_each_once() {
    let model = Model {
        inputs: vec![value_info("x", &[2, 2])],
        nodes: vec![node("Relu", &["x"], "r"), node("MatMul", &["r", "r"], "y")],
        initializers: vec![],
        outputs: vec![value_info("y", &[2, 2])],
    };

    let sites = Sites::of(&model.proto()).unwrap();

    assert_eq!(names(&sites), ["r", "y"]);
}

fn single_product(product: ptxc_onnx_proto::NodeProto, weights: &[u64]) -> ModelProto {
    let count = usize::try_from(weights.iter().product::<u64>()).unwrap();
    Model {
        inputs: vec![value_info("x", &[2, 2])],
        nodes: vec![product],
        initializers: vec![initializer("w", weights, vec![1.0; count])],
        outputs: vec![value_info("y", &[2, 2])],
    }
    .proto()
}

#[test]
fn a_product_reading_constants_first_is_rejected_by_its_name() {
    let mut matmul = node("MatMul", &["w", "x"], "y");
    matmul.name = Some("product".to_owned());
    let model = single_product(matmul, &[2, 2]);

    let error = Sites::of(&model).unwrap_err();

    assert!(
        matches!(error, QuantizeError::Product { ref node, .. } if node == "product"),
        "{error}"
    );
}

#[test]
fn an_unnamed_product_is_rejected_by_its_output() {
    let mut matmul = node("MatMul", &["w", "x"], "y");
    matmul.name = None;
    let model = single_product(matmul, &[2, 2]);

    let error = Sites::of(&model).unwrap_err();

    assert!(matches!(error, QuantizeError::Product { ref node, .. } if node == "y"), "{error}");
}

#[test]
fn weights_other_than_f32_are_rejected() {
    let mut model = single_product(node("MatMul", &["x", "w"], "y"), &[2, 2]);
    let graph = model.graph.as_mut().unwrap();
    graph.initializer[0] = ptxc_onnx::tensor_to_proto(
        &HostTensor::new(
            Shape::new(vec![Dim::new(2), Dim::new(2)]).unwrap(),
            TensorData::I64(vec![1; 4]),
        )
        .unwrap(),
        "w",
    )
    .unwrap();

    let error = Sites::of(&model).unwrap_err();

    assert!(
        matches!(error, QuantizeError::Product { reason, .. } if reason.contains("f32")),
        "{error}"
    );
}

#[test]
fn a_matmul_of_batched_weights_is_rejected() {
    let model = single_product(node("MatMul", &["x", "w"], "y"), &[2, 2, 2]);

    let error = Sites::of(&model).unwrap_err();

    assert!(matches!(error, QuantizeError::Product { .. }), "{error}");
}

#[test]
fn a_scaled_gemm_is_rejected() {
    let mut gemm = with_int(node("Gemm", &["x", "w"], "y"), "transB", 1);
    gemm.attribute.push(AttributeProto {
        name: Some("alpha".to_owned()),
        r#type: Some(AttributeType::Float as i32),
        f: Some(0.5),
        ..AttributeProto::default()
    });

    let error = Sites::of(&single_product(gemm, &[2, 2])).unwrap_err();

    assert!(matches!(error, QuantizeError::Product { .. }), "{error}");
}

#[test]
fn weights_two_products_read_are_rejected() {
    let model = Model {
        inputs: vec![value_info("x", &[2, 2])],
        nodes: vec![node("MatMul", &["x", "w"], "a"), node("MatMul", &["a", "w"], "y")],
        initializers: vec![initializer("w", &[2, 2], vec![1.0; 4])],
        outputs: vec![value_info("y", &[2, 2])],
    };

    let error = Sites::of(&model.proto()).unwrap_err();

    assert!(matches!(error, QuantizeError::Product { ref node, .. } if node == "y"), "{error}");
}
