//! Which weights a weights-only model quantizes: the matrices its `MatMul`s
//! multiply and its embedding tables, whose elements are most of a language
//! model's, as weights-only methods such as GPTQ and AWQ pick them.

use crate::sites::{int_attribute, ints_attribute};
use ptxc_core::Axis;
use ptxc_graph::ValueName;
use ptxc_onnx_proto::tensor_proto::DataType;
use ptxc_onnx_proto::{GraphProto, NodeProto, TensorProto};
use std::collections::{HashMap, HashSet};

pub(crate) const ROWS: Axis = Axis::new(0);
pub(crate) const COLUMNS: Axis = Axis::new(1);

/// The axis order that swaps a matrix's rows and columns.
const SWAPPED: [i64; 2] = [1, 0];

/// A constant matrix every reader of which wants one scale for each index
/// along `axis`: a product's output channels, or an embedding's rows.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct WeightMatrix {
    pub(crate) name: ValueName,
    pub(crate) axis: Axis,
    pub(crate) readers: MatrixReaders,
}

impl WeightMatrix {
    /// The axis of the inputs, or of an embedding's features.
    pub(crate) fn inputs_axis(&self) -> Axis {
        other_axis(self.axis)
    }

    /// The products it is multiplied in, if nothing else reads it.
    pub(crate) fn products(&self) -> &[Product] {
        match &self.readers {
            MatrixReaders::Products(products) => products,
            MatrixReaders::Embedding => &[],
        }
    }

    /// The one value it multiplies, if it multiplies no other and nothing but
    /// products read it.
    pub(crate) fn only_input(&self) -> Option<&ValueName> {
        let (first, others) = self.products().split_first()?;
        others.iter().all(|product| product.input == first.input).then_some(&first.input)
    }
}

/// What reads a weight matrix.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum MatrixReaders {
    /// Products alone.
    Products(Vec<Product>),
    /// An embedding, and products too if they share its table.
    Embedding,
}

/// A product by a weight matrix.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Product {
    /// The value the matrix multiplies.
    pub(crate) input: ValueName,
    pub(crate) output: ValueName,
}

/// How a matrix is read: the axis its readers want scales along, and who
/// they are.
struct MatrixUse {
    axis: Axis,
    readers: MatrixReaders,
}

impl MatrixUse {
    /// Both uses as one, if they want scales along the same axis.
    fn and(self, other: Self) -> Option<Self> {
        let readers = match (self.readers, other.readers) {
            (MatrixReaders::Products(mut products), MatrixReaders::Products(more)) => {
                products.extend(more);
                MatrixReaders::Products(products)
            }
            _ => MatrixReaders::Embedding,
        };
        (self.axis == other.axis).then_some(Self { axis: self.axis, readers })
    }

    /// The use of a matrix whose transpose has this one.
    fn transposed(self) -> Self {
        Self { axis: other_axis(self.axis), readers: self.readers }
    }
}

/// The axis of a matrix that `axis` is not.
fn other_axis(axis: Axis) -> Axis {
    if axis == COLUMNS { ROWS } else { COLUMNS }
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
            let MatrixUse { axis, readers } = readers.use_of(name)?;
            Some(WeightMatrix { name: ValueName::new(name.to_owned()), axis, readers })
        })
        .collect()
}

/// Whether `tensor` is a matrix of floats, and not an empty one.
fn is_float_matrix(tensor: &TensorProto) -> bool {
    let floats = [DataType::Float, DataType::Float16, DataType::Bfloat16];
    let is_matrix = tensor.dims.len() == 2 && !tensor.dims.contains(&0);
    is_matrix && floats.iter().any(|&dtype| tensor.data_type == Some(dtype as i32))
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

    /// How the matrix `name` is read, if its readers agree on one axis.
    fn use_of(&self, name: &str) -> Option<MatrixUse> {
        if self.graph_outputs.contains(name) {
            return None;
        }
        let mut uses =
            self.nodes.get(name)?.iter().map(|&(node, position)| self.use_by(node, position));
        let first = uses.next()??;
        uses.try_fold(first, |all, one| all.and(one?))
    }

    /// How `node` uses its input at `position`: a product wants a scale for
    /// each output channel, an embedding for each row, and a transpose what
    /// its readers want.
    fn use_by(&self, node: &NodeProto, position: usize) -> Option<MatrixUse> {
        if !node.domain.as_deref().unwrap_or_default().is_empty() {
            return None;
        }
        match (node.op_type.as_deref()?, position) {
            ("MatMul", 1) => {
                let input = ValueName::new(node.input.first()?.clone());
                let output = ValueName::new(node.output.first()?.clone());
                let readers = MatrixReaders::Products(vec![Product { input, output }]);
                Some(MatrixUse { axis: COLUMNS, readers })
            }
            ("Gather", 0) => (int_attribute(node, "axis").unwrap_or(0) == 0)
                .then_some(MatrixUse { axis: ROWS, readers: MatrixReaders::Embedding }),
            ("Transpose", 0) => {
                let swaps = ints_attribute(node, "perm").is_none_or(|order| order == SWAPPED);
                let of_transpose = self.use_of(node.output.first()?).filter(|_| swaps)?;
                Some(of_transpose.transposed())
            }
            _ => None,
        }
    }
}
