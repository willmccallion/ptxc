//! What gives a value: the shapes of producers that guards ask after.

use ptxc_graph::{Graph, KeepDims, Op, ReduceOp, ValueId};

/// The op of the node that gives `value`.
pub(super) fn producer_op(graph: &Graph, value: ValueId) -> Option<&Op> {
    Some(graph.node(graph.producer(value)?)?.op())
}

/// The first operand of the node that gives `value`.
fn source(graph: &Graph, value: ValueId) -> Option<ValueId> {
    graph.node(graph.producer(value)?)?.operands().iter().next().copied()
}

/// Whether `value` is a mean over its operand's last axis alone, kept.
pub(super) fn is_last_axis_mean(graph: &Graph, value: ValueId) -> bool {
    let Some(Op::Reduce(attrs)) = producer_op(graph, value) else { return false };
    let last = graph.value(value).ty().shape().dims().len().checked_sub(1);
    attrs.op == ReduceOp::Mean
        && attrs.keep_dims == KeepDims::Keep
        && attrs.axes.iter().map(|axis| Some(axis.index())).eq([last])
}

/// Whether `repeated` is `heads`, `(b, h, s, d)`, with each head `n` times
/// in a row: reshaped to `(b, h, 1, s, d)`, expanded to `(b, h, n, s, d)` and
/// reshaped to `(b, h * n, s, d)`.
pub(super) fn repeats_heads(graph: &Graph, heads: ValueId, repeated: ValueId) -> bool {
    let dims = |value: ValueId| -> Vec<u64> {
        graph.value(value).ty().shape().dims().iter().map(|dim| dim.get()).collect()
    };
    let Some(copied) = source(graph, repeated) else { return false };
    let Some(split) = source(graph, copied) else { return false };
    let [batch, count, sequence, size] = dims(heads)[..] else { return false };
    let [_, _, times, _, _] = dims(copied)[..] else { return false };
    // Holding as many elements as `repeated`, the expand copied that axis alone.
    source(graph, split) == Some(heads)
        && dims(split) == [batch, count, 1, sequence, size]
        && dims(repeated) == [batch, count * times, sequence, size]
}
