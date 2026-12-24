//! What a model quantizes, as D124 configures ONNX Runtime's QDQ quantizer:
//! the two multiplied inputs and the output of every `Conv`, `MatMul` and
//! `Gemm`, except convolutions of a graph input, which stay in float.

use crate::error::QuantizeError;
use ptxc_core::Axis;
use ptxc_graph::ValueName;
use ptxc_onnx_proto::tensor_proto::DataType;
use ptxc_onnx_proto::{GraphProto, ModelProto, NodeProto, TensorProto};
use std::collections::HashSet;

/// The products whose inputs and outputs are quantized.
const PRODUCTS: [&str; 3] = ["Conv", "MatMul", "Gemm"];

/// Constant weights a product multiplies, quantized per output channel.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct WeightSite {
    pub(crate) name: ValueName,
    /// The axis of the output channels.
    pub(crate) axis: Axis,
    /// The product's constant bias, if it has one, which ptxc and
    /// TensorRT sum on the grid of the input's scale times the weights'.
    pub(crate) bias: Option<BiasSite>,
}

/// A product's constant bias and the activation it multiplies.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct BiasSite {
    pub(crate) name: ValueName,
    pub(crate) input: ValueName,
}

/// The tensors of a model to quantize.
#[derive(Clone, Debug, Default)]
pub struct Sites {
    activations: Vec<ValueName>,
    weights: Vec<WeightSite>,
}

impl Sites {
    /// The tensors `model` quantizes.
    pub fn of(model: &ModelProto) -> Result<Self, QuantizeError> {
        let graph = model.graph.as_ref().ok_or(QuantizeError::NoGraph)?;
        let graph_inputs: HashSet<&str> = graph
            .input
            .iter()
            .filter_map(|input| input.name.as_deref())
            .filter(|&name| initializer(graph, name).is_none())
            .collect();
        let mut sites = Self::default();
        for node in graph.node.iter().filter(|node| is_quantized(node, &graph_inputs)) {
            sites.add_product(node, graph)?;
        }
        Ok(sites)
    }

    /// The activations to calibrate, each once, in the order first met.
    pub fn activations(&self) -> &[ValueName] {
        &self.activations
    }

    pub(crate) fn weights(&self) -> &[WeightSite] {
        &self.weights
    }

    fn add_product(&mut self, node: &NodeProto, graph: &GraphProto) -> Result<(), QuantizeError> {
        let unsupported = |reason| QuantizeError::Product { node: node_name(node), reason };
        let (Some(left), Some(right), Some(output)) =
            (node.input.first(), node.input.get(1), node.output.first())
        else {
            return Err(unsupported("fewer than two inputs or no output"));
        };
        if initializer(graph, left).is_some() {
            return Err(unsupported("constant first input"));
        }
        self.add_activation(left);
        if initializer(graph, right).is_some() {
            let weights = weight_site(node, graph, right).map_err(unsupported)?;
            if self.weights.iter().any(|site| site.name == weights.name) {
                return Err(unsupported("weights another product reads"));
            }
            self.weights.push(weights);
        } else {
            self.add_activation(right);
        }
        self.add_activation(output);
        Ok(())
    }

    fn add_activation(&mut self, name: &str) {
        if !self.activations.iter().any(|seen| seen.as_str() == name) {
            self.activations.push(ValueName::new(name.to_owned()));
        }
    }
}

/// Whether `node` is a product to quantize: a convolution of one of the
/// `graph_inputs` is not, as ONNX Runtime's quantizer is told to leave
/// ResNet-50's stem.
fn is_quantized(node: &NodeProto, graph_inputs: &HashSet<&str>) -> bool {
    let op = node.op_type.as_deref().unwrap_or_default();
    if !PRODUCTS.contains(&op) || !node.domain.as_deref().unwrap_or_default().is_empty() {
        return false;
    }
    let reads_graph_input = node.input.iter().any(|input| graph_inputs.contains(input.as_str()));
    !(op == "Conv" && reads_graph_input)
}

/// The weights `name` that `node` multiplies second.
fn weight_site(
    node: &NodeProto,
    graph: &GraphProto,
    name: &str,
) -> Result<WeightSite, &'static str> {
    check_f32(graph, name)?;
    let axis = channel_axis(node, graph, name)?;
    let bias = match node.input.get(2).filter(|bias| !bias.is_empty()) {
        Some(bias) => {
            check_f32(graph, bias).map_err(|_| "a bias other than f32 constants")?;
            let input = ValueName::new(node.input[0].clone());
            Some(BiasSite { name: ValueName::new(bias.clone()), input })
        }
        None => None,
    };
    Ok(WeightSite { name: ValueName::new(name.to_owned()), axis, bias })
}

/// The axis of the output channels of `node`'s weights `name`, as ONNX
/// Runtime picks it: a convolution's first, a `Gemm`'s first if it
/// transposes them and otherwise its second, a matrix `MatMul`'s second.
fn channel_axis(node: &NodeProto, graph: &GraphProto, name: &str) -> Result<Axis, &'static str> {
    let rank = initializer(graph, name).map(|tensor| tensor.dims.len());
    let is_scaled = ["alpha", "beta"].iter().any(|scale| {
        float_attribute(node, scale).is_some_and(|factor| factor.total_cmp(&1.0).is_ne())
    });
    match node.op_type.as_deref() {
        Some("Conv") => Ok(Axis::new(0)),
        Some("Gemm") if is_scaled => Err("a scaled Gemm"),
        Some("Gemm") if int_attribute(node, "transB") == Some(1) => Ok(Axis::new(0)),
        Some("Gemm") => Ok(Axis::new(1)),
        Some("MatMul") if rank == Some(2) => Ok(Axis::new(1)),
        _ => Err("weights other than a matrix"),
    }
}

pub(crate) fn int_attribute(node: &NodeProto, name: &str) -> Option<i64> {
    node.attribute.iter().find(|attribute| attribute.name.as_deref() == Some(name))?.i
}

pub(crate) fn ints_attribute<'n>(node: &'n NodeProto, name: &str) -> Option<&'n [i64]> {
    let attribute = node.attribute.iter().find(|attribute| attribute.name.as_deref() == Some(name));
    attribute.map(|attribute| attribute.ints.as_slice())
}

fn float_attribute(node: &NodeProto, name: &str) -> Option<f32> {
    node.attribute.iter().find(|attribute| attribute.name.as_deref() == Some(name))?.f
}

fn check_f32(graph: &GraphProto, name: &str) -> Result<(), &'static str> {
    let is_f32 = initializer(graph, name)
        .is_some_and(|tensor| tensor.data_type == Some(DataType::Float as i32));
    if is_f32 { Ok(()) } else { Err("weights other than f32") }
}

/// The initializer `name` of `graph`, if it has one.
pub(crate) fn initializer<'g>(graph: &'g GraphProto, name: &str) -> Option<&'g TensorProto> {
    graph.initializer.iter().find(|tensor| tensor.name.as_deref() == Some(name))
}

/// A node's name, or its first output's if it has none.
fn node_name(node: &NodeProto) -> String {
    node.name
        .clone()
        .filter(|name| !name.is_empty())
        .or_else(|| node.output.first().cloned())
        .unwrap_or_default()
}
