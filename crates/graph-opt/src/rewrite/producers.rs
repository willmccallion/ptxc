//! What gives a value: the shapes of producers that guards ask after.

use ptxc_graph::{Graph, KeepDims, Op, ReduceOp, ValueId};

/// The op of the node that gives `value`.
pub(super) fn producer_op(graph: &Graph, value: ValueId) -> Option<&Op> {
    Some(graph.node(graph.producer(value)?)?.op())
}

/// Whether `value` is a mean over its operand's last axis alone, kept.
pub(super) fn is_last_axis_mean(graph: &Graph, value: ValueId) -> bool {
    let Some(Op::Reduce(attrs)) = producer_op(graph, value) else { return false };
    let last = graph.value(value).ty().shape().dims().len().checked_sub(1);
    attrs.op == ReduceOp::Mean
        && attrs.keep_dims == KeepDims::Keep
        && attrs.axes.iter().map(|axis| Some(axis.index())).eq([last])
}
