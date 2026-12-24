//! Products' constant weights stored with their depth innermost and read
//! through a transpose fusion folds into the product (D94, D148, D163), as
//! TVM's weight layout transforms and TensorRT's builder pre-arrange a
//! product's weights.

use super::WEIGHTS_OPERAND;
use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::{Axis, ByteSize, Idx};
use ptxc_graph::{
    Graph, Layout, Node, NodeId, Op, OperandIndex, RewriteError, TransposeAttrs, Use, ValueDef,
    ValueId,
};

/// Stores the constant weights of products depth-innermost where a kernel
/// loads them faster so.
///
/// - **8-bit weights of integer products:** `ldmatrix.trans`, which loads an
///   operand stored otherwise, moves only 16-bit elements, so weights stored
///   `[K, N]`, as ONNX's products read them, are loaded a byte at a time
///   (D94, D148).
/// - **Every product's weights in a graph that keeps states:** such a graph
///   is a decoder's, whose program for one token multiplies one row. That
///   product reads whole columns, side by side when stored so (D107, D163),
///   whether it reads them as they are or through a cast (D171).
///
/// The pass stores them `[N, K]` and reads them through a transpose, which
/// the partitioner folds into the product, as it reads the stored depth
/// innermost.
#[derive(Clone, Copy, Debug)]
pub struct StoreWeightsDepthInnermost;

impl Pass for StoreWeightsDepthInnermost {
    fn name(&self) -> &'static str {
        "weights-depth-innermost"
    }

    fn run(&self, graph: &mut Graph) -> Result<PassReport, PassError> {
        let mut changed = false;
        for node in graph.topological_order()? {
            if let Some(weights) = depth_strided_weights(graph, node) {
                store_transposed(graph, weights)?;
                changed = true;
            }
        }
        if changed {
            graph.rewriter().compact();
        }
        Ok(PassReport { changed })
    }
}

/// The weights of `node`, if it is a product that gains from depth-innermost
/// weights and they are a constant stored row-major, their depth not
/// innermost, read only as such products' weights.
fn depth_strided_weights(graph: &Graph, node: NodeId) -> Option<ValueId> {
    let read = *graph.node(node)?.operands().get(OperandIndex::new(WEIGHTS_OPERAND))?;
    let weights = cast_from(graph, read).unwrap_or(read);
    let value = graph.value(weights);
    let ty = value.ty();
    let stored = matches!(value.def(), ValueDef::Constant(_)) && ty.layout() == Layout::RowMajor;
    let matrix = ty.shape().rank().get() >= 2;
    let only_weights = are_only_weights(graph, weights, ty.dtype().element_size());
    (stored && matrix && only_weights).then_some(weights)
}

/// What the cast giving `value` reads, if a cast gives it.
fn cast_from(graph: &Graph, value: ValueId) -> Option<ValueId> {
    let node = graph.node(graph.producer(value)?)?;
    matches!(node.op(), Op::Cast(_)).then(|| node.operands().iter().next().copied())?
}

/// Whether `value`, of `element` bytes each, is read only as the weights of
/// products that gain from them, directly or through casts.
fn are_only_weights(graph: &Graph, value: ValueId, element: ByteSize) -> bool {
    graph.uses(value).iter().all(|usage| match *usage {
        Use::Operand { node, index } => match graph.node(node).map(|node| (node.op(), node)) {
            Some((Op::Cast(_), cast)) => {
                cast.outputs().iter().all(|&cast| are_only_weights(graph, cast, element))
            }
            _ => index.index() == WEIGHTS_OPERAND && gains(graph, node, element),
        },
        Use::GraphOutput(_) => false,
    })
}

/// Whether `node` is a product whose weights, of `element` bytes each, load
/// faster stored depth-innermost.
fn gains(graph: &Graph, node: NodeId, element: ByteSize) -> bool {
    let is_decoder = !graph.states().is_empty();
    match graph.node(node).map(Node::op) {
        Some(Op::QMatMul(_) | Op::MatMulInteger(_)) => is_decoder || element == ByteSize::new(1),
        Some(Op::MatMul) => is_decoder,
        _ => false,
    }
}

/// Stores the constant `weights` with their last two axes swapped, and makes
/// their readers read that through a transpose.
fn store_transposed(graph: &mut Graph, weights: ValueId) -> Result<(), PassError> {
    let ValueDef::Constant(constant) = graph.value(weights).def() else { return Ok(()) };
    let swapped = graph.constant(constant).matrices_transposed()?.into_owned();
    let rank = swapped.shape().rank().get();
    let mut permutation: Vec<Axis> = (0..rank).map(Axis::new).collect();
    permutation.swap(rank - 2, rank - 1);
    let mut rewriter = graph.rewriter();
    let stored = rewriter.add_constant(swapped);
    let transpose = Op::Transpose(TransposeAttrs { permutation });
    let read = rewriter.add_node(transpose, vec![stored]).map_err(RewriteError::from)?;
    Ok(rewriter.replace_all_uses(weights, read[0])?)
}
