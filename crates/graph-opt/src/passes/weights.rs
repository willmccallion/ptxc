//! Products' constant weights stored with their depth innermost and read
//! through a transpose fusion folds into the product (D94, D148, D163), as
//! TVM's weight layout transforms and TensorRT's builder pre-arrange a
//! product's weights.

use super::WEIGHTS_OPERAND;
use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::{Axis, DType, HostTensor, Idx, LayoutError, Rank};
use ptxc_graph::{
    ConstantId, DequantizeAttrs, Graph, Layout, Node, NodeId, Op, OperandIndex, RewriteError,
    TransposeAttrs, Use, ValueDef, ValueId,
};
use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::thread;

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
///   whether it reads them as they are, through a cast (D171) or
///   dequantized, with their scales stored in the same order (D177).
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
        let mut strided = Vec::new();
        for node in graph.topological_order()? {
            if let Some(weights) = depth_strided_weights(graph, node)
                && !strided.contains(&weights)
            {
                strided.push(weights);
            }
        }
        if strided.is_empty() {
            return Ok(PassReport { changed: false });
        }
        let swapped = matrices_transposed(graph, &strided)?;
        for ((weights, _), swapped) in strided.into_iter().zip(swapped) {
            store_transposed(graph, weights, swapped)?;
        }
        graph.rewriter().compact();
        Ok(PassReport { changed: true })
    }
}

/// `weights` with their matrices transposed, on as many threads as the
/// machine runs at once: they are most of a model.
fn matrices_transposed(
    graph: &Graph,
    weights: &[(ValueId, ConstantId)],
) -> Result<Vec<HostTensor>, LayoutError> {
    let threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let share = weights.len().div_ceil(threads).max(1);
    let mut transposed: Vec<Option<Result<HostTensor, LayoutError>>> = Vec::new();
    transposed.resize_with(weights.len(), || None);
    thread::scope(|scope| {
        for (weights, transposed) in weights.chunks(share).zip(transposed.chunks_mut(share)) {
            let _ = scope.spawn(move || {
                for (&(_, constant), transposed) in weights.iter().zip(transposed) {
                    let matrices = graph.constant(constant).matrices_transposed();
                    *transposed = Some(matrices.map(Cow::into_owned));
                }
            });
        }
    });
    transposed.into_iter().flatten().collect()
}

/// The weights of `node`, if it is a product that gains from depth-innermost
/// weights and they are a constant stored row-major, their depth not
/// innermost, read only as such products' weights.
fn depth_strided_weights(graph: &Graph, node: NodeId) -> Option<(ValueId, ConstantId)> {
    let read = *graph.node(node)?.operands().get(OperandIndex::new(WEIGHTS_OPERAND))?;
    let weights = widened_from(graph, read).unwrap_or(read);
    let value = graph.value(weights);
    let ty = value.ty();
    let ValueDef::Constant(constant) = value.def() else { return None };
    let row_major = ty.layout() == Layout::RowMajor;
    let matrix = ty.shape().rank().get() >= 2;
    let only_weights = are_only_weights(graph, weights, ty.dtype());
    (row_major && matrix && only_weights).then_some((weights, constant))
}

/// Whether `node` is a transpose this pass reads weights through: of a
/// constant's matrices, for products that gain from its depth being innermost.
pub(super) fn reads_stored_weights(graph: &Graph, node: NodeId) -> bool {
    let Some(contents) = graph.node(node) else { return false };
    let (Op::Transpose(attrs), &[stored], &[weights]) = (
        contents.op(),
        contents.operands().iter().as_slice(),
        contents.outputs().iter().as_slice(),
    ) else {
        return false;
    };
    let (def, ty) = (graph.value(stored).def(), graph.value(stored).ty());
    matches!(def, ValueDef::Constant(_))
        && attrs.permutation == matrices_swapped(ty.shape().rank())
        && are_only_weights(graph, weights, ty.dtype())
}

/// The axes of a tensor of `rank`, two at least, with the last two swapped.
fn matrices_swapped(rank: Rank) -> Vec<Axis> {
    let mut permutation: Vec<Axis> = rank.axes().collect();
    if let [.., rows, columns] = permutation.as_mut_slice() {
        std::mem::swap(rows, columns);
    }
    permutation
}

/// What the cast or dequantize giving `value` reads, if one gives it.
fn widened_from(graph: &Graph, value: ValueId) -> Option<ValueId> {
    let node = graph.node(graph.producer(value)?)?;
    let widens = matches!(node.op(), Op::Cast(_) | Op::Dequantize(_));
    widens.then(|| node.operands().iter().next().copied())?
}

/// Whether `value`, of type `element`, is read only as the weights of
/// products that gain from them, directly, cast or dequantized.
fn are_only_weights(graph: &Graph, value: ValueId, element: DType) -> bool {
    graph.uses(value).iter().all(|usage| match *usage {
        Use::Operand { node, index } => match graph.node(node).map(|node| (node.op(), node)) {
            Some((Op::Cast(_) | Op::Dequantize(_), widening)) => {
                widening.outputs().iter().all(|&wide| are_only_weights(graph, wide, element))
            }
            _ => index.index() == WEIGHTS_OPERAND && gains(graph, node, element),
        },
        Use::GraphOutput(_) => false,
    })
}

/// Whether `node` is a product whose weights, of type `element`, load
/// faster stored depth-innermost.
fn gains(graph: &Graph, node: NodeId, element: DType) -> bool {
    let is_decoder = !graph.states().is_empty();
    match graph.node(node).map(Node::op) {
        Some(Op::QMatMul(_) | Op::MatMulInteger(_)) => {
            is_decoder || element.bits() == DType::I8.bits()
        }
        Some(Op::MatMul) => is_decoder,
        _ => false,
    }
}

/// Stores `swapped`, the constant `weights` with their last two axes swapped,
/// in their place, and makes their readers read that through a transpose: of
/// the weights, or, where a reader dequantizes them, of what it gives.
fn store_transposed(
    graph: &mut Graph,
    weights: ValueId,
    swapped: HostTensor,
) -> Result<(), PassError> {
    let permutation = matrices_swapped(swapped.shape().rank());
    let dequantizes = dequantizes_of(graph, weights);
    let stored = graph.rewriter().add_constant(swapped);
    for node in dequantizes {
        dequantize_transposed(graph, (node, stored), &permutation)?;
    }
    if !graph.uses(weights).is_empty() {
        replace_with_transpose(graph, (weights, stored), &permutation)?;
    }
    Ok(())
}

/// The nodes that dequantize `weights`.
fn dequantizes_of(graph: &Graph, weights: ValueId) -> Vec<NodeId> {
    let dequantizes =
        |node: &NodeId| matches!(graph.node(*node).map(Node::op), Some(Op::Dequantize(_)));
    let readers = graph.uses(weights).iter().filter_map(|usage| match *usage {
        Use::Operand { node, .. } => Some(node),
        Use::GraphOutput(_) => None,
    });
    readers.filter(dequantizes).collect()
}

/// Replaces `node`, which dequantizes a constant, with a transpose of what
/// `stored`, the constant with its axes in the order of `permutation`,
/// dequantizes to on scales moved with it. A permutation that swaps two axes
/// undoes itself.
fn dequantize_transposed(
    graph: &mut Graph,
    (node, stored): (NodeId, ValueId),
    permutation: &[Axis],
) -> Result<(), PassError> {
    let Some(dequantize) = graph.node(node) else { return Ok(()) };
    let (Op::Dequantize(attrs), &[weights], &[read]) = (
        dequantize.op(),
        dequantize.operands().iter().as_slice(),
        dequantize.outputs().iter().as_slice(),
    ) else {
        return Ok(());
    };
    let shape = graph.value(weights).ty().shape();
    let Some(params) = attrs.params.transposed(shape, permutation) else { return Ok(()) };
    let attrs = DequantizeAttrs { params, output: attrs.output };
    let dequantized = graph
        .rewriter()
        .add_node(Op::Dequantize(attrs), vec![stored])
        .map_err(RewriteError::from)?;
    replace_with_transpose(graph, (read, dequantized[0]), permutation)?;
    Ok(graph.rewriter().erase_node(node)?)
}

/// Makes the readers of `read` read a transpose of `stored` instead.
fn replace_with_transpose(
    graph: &mut Graph,
    (read, stored): (ValueId, ValueId),
    permutation: &[Axis],
) -> Result<(), PassError> {
    let mut rewriter = graph.rewriter();
    let transpose = Op::Transpose(TransposeAttrs { permutation: permutation.to_vec() });
    let transposed = rewriter.add_node(transpose, vec![stored]).map_err(RewriteError::from)?;
    Ok(rewriter.replace_all_uses(read, transposed[0])?)
}
