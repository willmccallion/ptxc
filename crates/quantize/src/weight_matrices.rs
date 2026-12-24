//! Which weights a weights-only model quantizes: the matrices its `MatMul`s
//! multiply and its embedding tables, whose elements are most of a language
//! model's, as weights-only methods such as GPTQ and AWQ pick them.

use crate::sites::{int_attribute, ints_attribute};
use ptxc_core::Axis;
use ptxc_graph::ValueName;
use ptxc_onnx_proto::tensor_proto::DataType;
use ptxc_onnx_proto::{GraphProto, NodeProto, TensorProto};
use std::collections::{HashMap, HashSet};

const ROWS: Axis = Axis::new(0);
const COLUMNS: Axis = Axis::new(1);

/// The axis order that swaps a matrix's rows and columns.
const SWAPPED: [i64; 2] = [1, 0];

/// A constant matrix every reader of which wants one scale for each index
/// along `axis`: a product's output channels, or an embedding's rows.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct WeightMatrix {
    pub(crate) name: ValueName,
    pub(crate) axis: Axis,
}

/// The matrices of `graph` to quantize, in the order it holds them. One
/// whose readers want scales along different axes, or that anything but a
/// product or an embedding reads, stays in float.
pub(crate) fn weight_matrices(graph: &GraphProto) -> Vec<WeightMatrix> {
    let readers = Readers::of(graph);
    let matrices = graph.initializer.iter().filter(|tensor| is_float_matrix(tensor));
    matrices
        .filter_map(|tensor| {
            let name = tensor.name.as_deref()?;
            let axis = readers.scale_axis(name)?;
            Some(WeightMatrix { name: ValueName::new(name.to_owned()), axis })
        })
        .collect()
}

fn is_float_matrix(tensor: &TensorProto) -> bool {
    let floats = [DataType::Float, DataType::Float16, DataType::Bfloat16];
    tensor.dims.len() == 2 && floats.iter().any(|&dtype| tensor.data_type == Some(dtype as i32))
}

/// Who reads each tensor of a graph.
struct Readers<'g> {
    /// Each tensor's readers, with which of their inputs it is.
    nodes: HashMap<&'g str, Vec<(&'g NodeProto, usize)>>,
    graph_outputs: HashSet<&'g str>,
}

impl<'g> Readers<'g> {
    fn of(graph: &'g GraphProto) -> Self {
        let mut nodes: HashMap<&str, Vec<_>> = HashMap::new();
        for node in &graph.node {
            for (position, input) in node.input.iter().enumerate() {
                nodes.entry(input).or_default().push((node, position));
            }
        }
        let graph_outputs =
            graph.output.iter().filter_map(|output| output.name.as_deref()).collect();
        Self { nodes, graph_outputs }
    }

    /// The axis every reader of the matrix `name` wants scales along, if
    /// they agree on one.
    fn scale_axis(&self, name: &str) -> Option<Axis> {
        if self.graph_outputs.contains(name) {
            return None;
        }
        let mut axes =
            self.nodes.get(name)?.iter().map(|&(node, position)| self.wanted_axis(node, position));
        let first = axes.next()??;
        axes.all(|axis| axis == Some(first)).then_some(first)
    }

    /// The axis along which `node` wants the scales of its input at
    /// `position`: a product's output channels, an embedding's rows, or
    /// through a transpose, what its readers want.
    fn wanted_axis(&self, node: &NodeProto, position: usize) -> Option<Axis> {
        if !node.domain.as_deref().unwrap_or_default().is_empty() {
            return None;
        }
        match (node.op_type.as_deref()?, position) {
            ("MatMul", 1) => Some(COLUMNS),
            ("Gather", 0) => (int_attribute(node, "axis").unwrap_or(0) == 0).then_some(ROWS),
            ("Transpose", 0) => {
                let swaps = ints_attribute(node, "perm").is_none_or(|order| order == SWAPPED);
                let transposed = self.scale_axis(node.output.first()?).filter(|_| swaps)?;
                Some(if transposed == COLUMNS { ROWS } else { COLUMNS })
            }
            _ => None,
        }
    }
}
