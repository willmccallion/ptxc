//! The constant 8-bit weights of integer products stored with their depth
//! innermost and read through a transpose fusion folds into the product
//! (D94, D148), as TVM's weight layout transforms and TensorRT's builder
//! pre-arrange a product's weights, so tensor cores load their fragments
//! with `ldmatrix` rather than a byte at a time.

use super::WEIGHTS_OPERAND;
use super::const_fold::fold;
use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::{Axis, ByteSize, Idx};
use ptxc_graph::{
    Graph, Layout, NodeId, Op, OperandIndex, RewriteError, TransposeAttrs, Use, ValueDef, ValueId,
};

/// Stores each integer product's constant 8-bit weights depth-innermost.
///
/// `ldmatrix.trans`, which loads an operand stored otherwise, moves only
/// 16-bit elements, so 8-bit weights stored `[K, N]`, as ONNX's products
/// read them, are loaded a byte at a time (D94). The pass stores them
/// `[N, K]` and reads them through a transpose, which the partitioner folds
/// into the product, as it reads the stored depth innermost.
#[derive(Clone, Copy, Debug)]
pub struct StoreByteWeightsDepthInnermost;

impl Pass for StoreByteWeightsDepthInnermost {
    fn name(&self) -> &'static str {
        "byte-weights-depth-innermost"
    }

    fn run(&self, graph: &mut Graph) -> Result<PassReport, PassError> {
        let mut changed = false;
        for node in graph.topological_order()? {
            if let Some(weights) = depth_strided_weights(graph, node) {
                read_transposed(graph, node, weights)?;
                changed = true;
            }
        }
        if changed {
            graph.rewriter().compact();
        }
        Ok(PassReport { changed })
    }
}

/// The weights of `node`, if it is an integer product whose weights are a
/// constant of 8-bit elements stored row-major, its depth not innermost,
/// read only as such products' weights.
fn depth_strided_weights(graph: &Graph, node: NodeId) -> Option<ValueId> {
    let contents = graph.node(node)?;
    if !is_byte_product(contents.op()) {
        return None;
    }
    let weights = *contents.operands().get(OperandIndex::new(WEIGHTS_OPERAND))?;
    let value = graph.value(weights);
    let ty = value.ty();
    let byte = ty.dtype().element_size() == ByteSize::new(1);
    let stored = matches!(value.def(), ValueDef::Constant(_)) && ty.layout() == Layout::RowMajor;
    let matrix = ty.shape().rank().get() >= 2;
    let only_weights = graph.uses(weights).iter().all(|usage| match *usage {
        Use::Operand { node, index } => {
            index.index() == WEIGHTS_OPERAND
                && graph.node(node).is_some_and(|reader| is_byte_product(reader.op()))
        }
        Use::GraphOutput(_) => false,
    });
    (byte && stored && matrix && only_weights).then_some(weights)
}

/// Whether `op` is a product of integer or 8-bit float operands.
const fn is_byte_product(op: &Op) -> bool {
    matches!(op, Op::QMatMul(_) | Op::MatMulInteger(_))
}

/// Makes the product `node` read `weights` through a transpose of their
/// transpose, the inner one folded into a constant stored depth-innermost.
fn read_transposed(graph: &mut Graph, node: NodeId, weights: ValueId) -> Result<(), PassError> {
    let Some(contents) = graph.node(node) else { return Ok(()) };
    let op = contents.op().clone();
    let mut operands: Vec<ValueId> = contents.operands().iter().copied().collect();
    let outputs: Vec<ValueId> = contents.outputs().iter().copied().collect();
    let rank = graph.value(weights).ty().shape().rank().get();
    let mut permutation: Vec<Axis> = (0..rank).map(Axis::new).collect();
    permutation.swap(rank - 2, rank - 1);
    let transpose = || Op::Transpose(TransposeAttrs { permutation: permutation.clone() });
    let mut rewriter = graph.rewriter();
    let stored = rewriter.add_node(transpose(), vec![weights]).map_err(RewriteError::from)?;
    let read = rewriter.add_node(transpose(), vec![stored[0]]).map_err(RewriteError::from)?;
    operands[WEIGHTS_OPERAND] = read[0];
    let replaced = rewriter.add_node(op, operands).map_err(RewriteError::from)?;
    for (old, new) in outputs.into_iter().zip(replaced) {
        rewriter.replace_all_uses(old, new)?;
    }
    rewriter.erase_node(node)?;
    if let Some(inner) = graph.producer(stored[0]) {
        let folded = fold(graph, inner)?;
        debug_assert!(folded, "a transpose of constant weights folds");
    }
    Ok(())
}
