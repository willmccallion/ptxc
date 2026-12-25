use crate::models::{
    Model, external, f32_tensor, initializer, matmul, node, value_info, with_int, with_ints,
};
use crate::qdq::{dequantize_axis, initializer_of};
use crate::weights::{f32s, int8s};
use ptxc_core::float::{Bf16, F16};
use ptxc_core::{Axis, DType, Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_interp::Interpreter;
use ptxc_onnx::{ImportOptions, import_model_proto, tensor_to_proto};
use ptxc_onnx_proto::tensor_proto::DataType;
use ptxc_onnx_proto::{GraphProto, ModelProto, NodeProto, TensorProto};
use ptxc_quantize::{QuantizeError, WeightGrids, weights_only_model};

/// A model reading the `[2, 2]` constant `w` through `nodes`, the last of
/// which writes its output `y`.
fn reading_w(nodes: Vec<NodeProto>) -> ModelProto {
    let output = nodes.last().unwrap().output[0].clone();
    Model {
        inputs: vec![value_info("x", &[2, 2])],
        nodes,
        initializers: vec![initializer("w", &[2, 2], vec![127.0, 254.0, 0.0, 0.0])],
        outputs: vec![value_info(&output, &[2, 2])],
    }
    .proto()
}

/// The axis `w` is quantized along, or `None` if it stays in float.
fn quantized_axis(nodes: Vec<NodeProto>) -> Option<Axis> {
    match weights_only_model(&reading_w(nodes), WeightGrids::Int8, None) {
        Ok(quantized) => {
            assert!(initializer_of(&quantized, "w").is_none());
            dequantize_axis(&quantized, "w")
        }
        Err(QuantizeError::NoMatrices) => None,
        Err(error) => panic!("{error}"),
    }
}

/// `matmul()` with its weights `w` in `weights`' type.
fn matmul_of(weights: TensorData) -> ModelProto {
    let mut model = matmul();
    let shape = Shape::new(vec![Dim::new(3), Dim::new(2)]).unwrap();
    let w = HostTensor::new(shape, weights).unwrap();
    model.graph.as_mut().unwrap().initializer = vec![tensor_to_proto(&w, "w").unwrap()];
    model
}

fn with_opset(mut model: ModelProto, opset: i64) -> ModelProto {
    model.opset_import[0].version = Some(opset);
    model
}

#[test]
fn a_products_weights_are_quantized_for_each_output_channel() {
    let axis = quantized_axis(vec![node("MatMul", &["x", "w"], "y")]);

    assert_eq!(axis, Some(Axis::new(1)));
}

#[test]
fn an_embedding_is_quantized_for_each_row() {
    for gather in
        [node("Gather", &["w", "i"], "y"), with_int(node("Gather", &["w", "i"], "y"), "axis", 0)]
    {
        assert_eq!(quantized_axis(vec![gather]), Some(Axis::new(0)));
    }
}

#[test]
fn an_embedding_that_is_also_the_output_layer_is_quantized_for_each_row() {
    let transposes = [
        node("Transpose", &["w"], "t"),
        with_ints(node("Transpose", &["w"], "t"), "perm", &[1, 0]),
    ];
    for transpose in transposes {
        let axis = quantized_axis(vec![
            node("Gather", &["w", "i"], "e"),
            transpose,
            node("MatMul", &["e", "t"], "y"),
        ]);

        assert_eq!(axis, Some(Axis::new(0)));
    }
}

#[test]
fn an_embedding_transposed_and_looked_up_by_column_is_quantized_for_each_column() {
    let axis =
        quantized_axis(vec![node("Transpose", &["w"], "t"), node("Gather", &["t", "i"], "y")]);

    assert_eq!(axis, Some(Axis::new(1)));
}

#[test]
fn a_matrix_other_nodes_read_stays_in_float() {
    let cases = [
        vec![node("MatMul", &["w", "x"], "y")],
        vec![node("Add", &["x", "w"], "y")],
        vec![with_int(node("Gather", &["w", "i"], "y"), "axis", 1)],
        vec![node("Gather", &["x", "w"], "y")],
        vec![node("MatMul", &["x", "w"], "p"), node("Add", &["p", "w"], "y")],
        vec![node("MatMul", &["x", "w"], "p"), node("Gather", &["w", "p"], "y")],
        vec![
            with_ints(node("Transpose", &["w"], "t"), "perm", &[0, 1]),
            node("MatMul", &["x", "t"], "y"),
        ],
        vec![node("Transpose", &["w"], "y")],
        vec![NodeProto {
            domain: Some("com.example".to_owned()),
            ..node("MatMul", &["x", "w"], "y")
        }],
    ];
    for nodes in cases {
        assert_eq!(quantized_axis(nodes.clone()), None, "{nodes:?}");
    }
}

#[test]
fn a_matrix_the_model_outputs_stays_in_float() {
    let mut model = reading_w(vec![node("MatMul", &["x", "w"], "y")]);
    model.graph.as_mut().unwrap().output.push(value_info("w", &[2, 2]));

    let error = weights_only_model(&model, WeightGrids::Int8, None).unwrap_err();

    assert!(matches!(error, QuantizeError::NoMatrices), "{error}");
}

#[test]
fn weights_that_are_no_float_matrix_are_left_as_they_were() {
    let shape = Shape::new(vec![Dim::new(2), Dim::new(2)]).unwrap();
    let integers = HostTensor::new(shape, TensorData::I32(vec![1; 4])).unwrap();
    let weights: [TensorProto; 3] = [
        tensor_to_proto(&integers, "w").unwrap(),
        initializer("w", &[2, 1, 2], vec![1.0; 4]),
        initializer("w", &[2, 0], vec![]),
    ];
    for w in weights {
        let mut model = reading_w(vec![node("MatMul", &["x", "w"], "y")]);
        model.graph.as_mut().unwrap().initializer = vec![w];

        let error = weights_only_model(&model, WeightGrids::Int8, None).unwrap_err();

        assert!(matches!(error, QuantizeError::NoMatrices), "{error}");
    }
}

#[test]
fn only_the_weights_are_quantized() {
    let quantized = weights_only_model(&matmul(), WeightGrids::Int8, None).unwrap();

    let nodes = &quantized.graph.as_ref().unwrap().node;
    let ops: Vec<&str> = nodes.iter().map(NodeProto::op_type).collect();
    assert_eq!(ops, ["DequantizeLinear", "Relu", "MatMul"]);
    assert_eq!(nodes[2].input, ["r", "w_dequantized"]);
}

#[test]
fn each_scale_is_the_channels_largest_magnitude_over_127() {
    let model = matmul_of(TensorData::F32(vec![127.0, -254.0, -63.5, 2.0, 1.0, -5.0]));

    let quantized = weights_only_model(&model, WeightGrids::Int8, None).unwrap();

    assert_eq!(f32s(initializer_of(&quantized, "w_scale").unwrap()), [1.0, 2.0]);
    assert_eq!(
        int8s(initializer_of(&quantized, "w_quantized").unwrap()),
        [127, -127, -64, 1, 1, -2]
    );
}

#[test]
fn f16_scales_are_the_least_that_clip_no_weight() {
    let f16 = |value| F16::from_f32(value);
    let weights = [127.0, 1.0, 0.0, 3.0, 0.0, 0.0].map(f16).to_vec();

    let quantized =
        weights_only_model(&matmul_of(TensorData::F16(weights)), WeightGrids::Int8, None).unwrap();

    let TensorData::F16(scales) = initializer_of(&quantized, "w_scale").unwrap().into_parts().1
    else {
        panic!("scales are of the weights' type")
    };
    let below = F16::from_bits(scales[1].to_bits() - 1).to_f32();
    assert_eq!(scales[0].to_f32(), 1.0);
    assert!(below < 3.0 / 127.0 && scales[1].to_f32() >= 3.0 / 127.0, "{scales:?}");
}

#[test]
fn bf16_scales_are_the_least_that_clip_no_weight() {
    let bf16 = |value| Bf16::from_f32(value);
    for largest in [1.0_f32, 1.5, 3.0, 5.0, 0.01] {
        let weights = [127.0, largest, 0.0, 0.0, 0.0, 0.0].map(bf16).to_vec();
        let wanted = bf16(largest).to_f32() / 127.0;

        let quantized =
            weights_only_model(&matmul_of(TensorData::Bf16(weights)), WeightGrids::Int8, None)
                .unwrap();

        let TensorData::Bf16(scales) =
            initializer_of(&quantized, "w_scale").unwrap().into_parts().1
        else {
            panic!("scales are of the weights' type")
        };
        let below = Bf16::from_bits(scales[1].to_bits() - 1).to_f32();
        assert_eq!(scales[0].to_f32(), 1.0);
        assert!(below < wanted && scales[1].to_f32() >= wanted, "{largest}: {scales:?}");
    }
}

#[test]
fn the_quantized_model_multiplies_by_the_weights_its_grids_hold() {
    let model = matmul_of(TensorData::F32(vec![127.0, 254.0, -63.5, 2.0, 1.0, -5.0]));

    let quantized = weights_only_model(&model, WeightGrids::Int8, None).unwrap();

    // The columns are held as [127, -64, 1] and [254, 2, -4].
    let graph = import_model_proto(&quantized, &ImportOptions::default()).unwrap();
    let x = f32_tensor(&[2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
    let y = Interpreter::new(&graph).evaluate(&[x]).unwrap().remove(0);
    assert_eq!(f32s(y), [127.0, 254.0, -63.0, -2.0]);
}

#[test]
fn constants_kept_in_files_are_read_into_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let mut model = matmul();
    let graph = model.graph.as_mut().unwrap();
    graph.node.push(node("Add", &["y", "b"], "z"));
    graph.output = vec![value_info("z", &[2, 2])];
    graph.initializer = vec![
        external(initializer("w", &[3, 2], vec![127.0; 6]), dir.path()),
        external(initializer("b", &[2], vec![3.0, -4.0]), dir.path()),
    ];

    let quantized = weights_only_model(&model, WeightGrids::Int8, Some(dir.path())).unwrap();

    assert_eq!(int8s(initializer_of(&quantized, "w_quantized").unwrap()), [127; 6]);
    assert_eq!(f32s(initializer_of(&quantized, "b").unwrap()), [3.0, -4.0]);
}

#[test]
fn constants_kept_in_the_model_stay_as_they_were_written() {
    let bias = TensorProto {
        name: Some("b".to_owned()),
        data_type: Some(DataType::Float as i32),
        dims: vec![2],
        float_data: vec![3.0, -4.0],
        ..TensorProto::default()
    };
    let mut model = matmul();
    model.graph.as_mut().unwrap().initializer.push(bias.clone());

    let quantized = weights_only_model(&model, WeightGrids::Int8, None).unwrap();

    assert!(quantized.graph.unwrap().initializer.contains(&bias));
}

#[test]
fn an_opset_that_cannot_read_the_weights_back_is_rejected() {
    let f32s = TensorData::F32(vec![1.0; 6]);
    let bf16s = TensorData::Bf16(vec![Bf16::from_f32(1.0); 6]);
    let quantize = |weights: &TensorData, opset| {
        weights_only_model(&with_opset(matmul_of(weights.clone()), opset), WeightGrids::Int8, None)
    };

    for (weights, needed) in [(f32s, 13), (bf16s, 19)] {
        let error = quantize(&weights, needed - 1).unwrap_err();
        assert!(
            matches!(error, QuantizeError::Opset { opset, needed: n, weights: dtype, grid: DType::I8 }
                if opset == needed - 1 && n == needed && dtype == weights.dtype()),
            "{error}"
        );
        assert!(quantize(&weights, needed).is_ok());
    }
}

#[test]
fn only_the_onnx_domains_opset_counts() {
    let mut model = with_opset(matmul(), 12);
    model.opset_import[0].domain = Some("com.example".to_owned());
    let mut onnx = model.opset_import[0].clone();
    for domain in [None, Some(String::new()), Some("ai.onnx".to_owned())] {
        onnx.domain = domain;
        onnx.version = Some(21);
        model.opset_import.truncate(1);
        model.opset_import.push(onnx.clone());

        assert!(weights_only_model(&model, WeightGrids::Int8, None).is_ok(), "{onnx:?}");
    }
}

#[test]
fn a_model_with_nested_graphs_is_rejected() {
    let nested = GraphProto::default();
    for (g, graphs) in [(Some(nested.clone()), vec![]), (None, vec![nested])] {
        let mut branch = with_int(node("If", &["c"], "z"), "then_branch", 0);
        branch.attribute[0].g = g;
        branch.attribute[0].graphs = graphs;
        let mut model = matmul();
        model.graph.as_mut().unwrap().node.push(branch);

        let error = weights_only_model(&model, WeightGrids::Int8, None).unwrap_err();

        assert!(matches!(error, QuantizeError::NestedGraph(ref op) if op == "If"), "{error}");
    }
}

#[test]
fn non_finite_weights_are_rejected() {
    let model = matmul_of(TensorData::Bf16(
        [1.0, f32::NAN, 0.0, 0.0, 0.0, 0.0].map(Bf16::from_f32).to_vec(),
    ));

    let error = weights_only_model(&model, WeightGrids::Int8, None).unwrap_err();

    assert!(matches!(error, QuantizeError::NonFiniteWeights), "{error}");
}
