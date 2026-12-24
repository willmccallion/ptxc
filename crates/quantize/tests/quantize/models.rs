//! Small ONNX models built by hand.

use ptxc_core::{Dim, HostTensor, Shape, TensorData};
use ptxc_onnx::tensor_to_proto;
use ptxc_onnx_proto::attribute_proto::AttributeType;
use ptxc_onnx_proto::tensor_proto::{DataLocation, DataType};
use ptxc_onnx_proto::tensor_shape_proto::{Dimension, dimension};
use ptxc_onnx_proto::type_proto::{Tensor, Value};
use ptxc_onnx_proto::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto,
    TensorProto, TensorShapeProto, TypeProto, ValueInfoProto,
};
use std::path::Path;

pub(crate) fn f32_tensor(dims: &[u64], values: Vec<f32>) -> HostTensor {
    let shape = Shape::new(dims.iter().map(|&d| Dim::new(d)).collect()).unwrap();
    HostTensor::new(shape, TensorData::F32(values)).unwrap()
}

pub(crate) fn initializer(name: &str, dims: &[u64], values: Vec<f32>) -> TensorProto {
    tensor_to_proto(&f32_tensor(dims, values), name).unwrap()
}

/// `tensor`, f32, kept in a file of its own in `model_dir`.
pub(crate) fn external(mut tensor: TensorProto, model_dir: &Path) -> TensorProto {
    let file = format!("{}.bin", tensor.name());
    std::fs::write(model_dir.join(&file), tensor.raw_data.take().unwrap()).unwrap();
    tensor.data_location = Some(DataLocation::External as i32);
    tensor.external_data =
        vec![StringStringEntryProto { key: Some("location".to_owned()), value: Some(file) }];
    tensor
}

pub(crate) fn value_info(name: &str, dims: &[i64]) -> ValueInfoProto {
    let dim = dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(dimension::Value::DimValue(extent)),
            ..Dimension::default()
        })
        .collect();
    let tensor =
        Tensor { elem_type: Some(DataType::Float as i32), shape: Some(TensorShapeProto { dim }) };
    ValueInfoProto {
        name: Some(name.to_owned()),
        r#type: Some(TypeProto { value: Some(Value::TensorType(tensor)), ..TypeProto::default() }),
        ..ValueInfoProto::default()
    }
}

pub(crate) fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        op_type: Some(op.to_owned()),
        name: Some(output.to_owned()),
        input: inputs.iter().map(|&name| name.to_owned()).collect(),
        output: vec![output.to_owned()],
        ..NodeProto::default()
    }
}

pub(crate) fn with_int(mut node: NodeProto, name: &str, value: i64) -> NodeProto {
    node.attribute.push(AttributeProto {
        name: Some(name.to_owned()),
        r#type: Some(AttributeType::Int as i32),
        i: Some(value),
        ..AttributeProto::default()
    });
    node
}

pub(crate) fn with_ints(mut node: NodeProto, name: &str, values: &[i64]) -> NodeProto {
    node.attribute.push(AttributeProto {
        name: Some(name.to_owned()),
        r#type: Some(AttributeType::Ints as i32),
        ints: values.to_vec(),
        ..AttributeProto::default()
    });
    node
}

pub(crate) struct Model {
    pub(crate) inputs: Vec<ValueInfoProto>,
    pub(crate) nodes: Vec<NodeProto>,
    pub(crate) initializers: Vec<TensorProto>,
    pub(crate) outputs: Vec<ValueInfoProto>,
}

impl Model {
    pub(crate) fn proto(self) -> ModelProto {
        let graph = GraphProto {
            name: Some("test".to_owned()),
            node: self.nodes,
            initializer: self.initializers,
            input: self.inputs,
            output: self.outputs,
            ..GraphProto::default()
        };
        ModelProto {
            ir_version: Some(10),
            opset_import: vec![OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(21),
            }],
            graph: Some(graph),
            ..ModelProto::default()
        }
    }
}

/// `y = relu(x) · w`: a `[2, 3]` input times `[3, 2]` weights.
pub(crate) fn matmul() -> ModelProto {
    Model {
        inputs: vec![value_info("x", &[2, 3])],
        nodes: vec![node("Relu", &["x"], "r"), node("MatMul", &["r", "w"], "y")],
        initializers: vec![initializer("w", &[3, 2], vec![0.5, -1.0, 0.25, 2.0, -0.75, 1.5])],
        outputs: vec![value_info("y", &[2, 2])],
    }
    .proto()
}
