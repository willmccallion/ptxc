//! Convolution inputs whose channels fill no asynchronous copy padded with
//! zero channels, as cuDNN's and TensorRT's first layers pad an image's
//! three channels to four (D141).

use super::const_fold::fold;
use super::{INPUT_OPERAND, RUN_BYTES, WEIGHTS_OPERAND};
use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::{ByteDType, Dim, Granularity, HostTensor, Idx, QuantParams};
use ptxc_graph::{
    AxisPadding, Graph, NodeId, Op, OperandIndex, PadAttrs, PadMode, Padding, RewriteError,
    ValueDef, ValueId,
};

/// The axis a convolution's input and weights store their channels on.
const CHANNEL_AXIS: usize = 1;

/// Pads convolution inputs whose channels at a position are not whole
/// 4-byte words, the shortest asynchronous copy.
///
/// They are padded up to whole words, with zero channels of the input and
/// zero weights for them: f16, bf16 and 8-bit inputs of three channels, not
/// f32 ones.
///
/// The padded input is a value of its own, which the layout pass stores
/// channels-last, so the convolution's tiles copy a position's channels as
/// one run instead of loading each element on its own (#336). A quantized
/// convolution is padded where zero is its operands' zero point, as FP8's
/// always is, so the added products are exactly zero.
#[derive(Clone, Copy, Debug)]
pub struct PadConvChannels;

impl Pass for PadConvChannels {
    fn name(&self) -> &'static str {
        "pad-conv-channels"
    }

    fn run(&self, graph: &mut Graph) -> Result<PassReport, PassError> {
        let mut changed = false;
        for node in graph.topological_order()? {
            if let Some(channels) = padded_channels(graph, node) {
                pad_channels(graph, node, channels)?;
                changed = true;
            }
        }
        if changed {
            graph.rewriter().compact();
        }
        Ok(PassReport { changed })
    }
}

/// The channels `node`'s input is padded to, if it is an ungrouped
/// convolution with constant weights whose input's channels at a position
/// are not whole words: the fewest that are.
fn padded_channels(graph: &Graph, node: NodeId) -> Option<Dim> {
    let contents = graph.node(node)?;
    let pads_with_zero = match contents.op() {
        Op::Conv(attrs) => attrs.groups.get() == 1,
        Op::QConv(attrs) => {
            let zero_points_zero =
                [&attrs.input, &attrs.weights].into_iter().all(zero_points_are_zero);
            attrs.conv.groups.get() == 1 && zero_points_zero
        }
        _ => false,
    };
    let input = *contents.operands().get(OperandIndex::new(INPUT_OPERAND))?;
    let weights = *contents.operands().get(OperandIndex::new(WEIGHTS_OPERAND))?;
    let constant_weights = matches!(graph.value(weights).def(), ValueDef::Constant(_));
    if !(pads_with_zero && constant_weights) {
        return None;
    }
    let ty = graph.value(input).ty();
    let element = ByteDType::new(ty.dtype())?.element_size().get();
    let channels = ty.shape().dims().get(CHANNEL_AXIS)?.get();
    let word = RUN_BYTES[0];
    let bytes = channels.checked_mul(element)?;
    if bytes.is_multiple_of(word) {
        return None;
    }
    Some(Dim::new(bytes.next_multiple_of(word) / element))
}

/// Whether every one of `params`' zero points is 0, so a padded channel's
/// products are exactly zero. A convolution's input has one map and its
/// weights' maps vary only along the output channels, not the padded ones.
fn zero_points_are_zero(params: &QuantParams) -> bool {
    match params.granularity() {
        Granularity::PerTensor(map) => map.zero_point.get() == 0,
        Granularity::PerAxis { maps, .. } => maps.iter().all(|map| map.zero_point.get() == 0),
    }
}

/// Makes the convolution `node` read its input and weights padded to
/// `channels` channels: the input through a new `Pad`, the weights through
/// one folded into a constant once the new convolution reads it.
fn pad_channels(graph: &mut Graph, node: NodeId, channels: Dim) -> Result<(), PassError> {
    let Some(contents) = graph.node(node) else { return Ok(()) };
    let op = contents.op().clone();
    let mut operands: Vec<ValueId> = contents.operands().iter().copied().collect();
    let outputs: Vec<ValueId> = contents.outputs().iter().copied().collect();
    for operand in operands.iter_mut().take(WEIGHTS_OPERAND + 1) {
        *operand = padded(graph, *operand, channels)?;
    }
    let padded_weights = graph.producer(operands[WEIGHTS_OPERAND]);
    let mut rewriter = graph.rewriter();
    let replaced = rewriter.add_node(op, operands).map_err(RewriteError::from)?;
    for (old, new) in outputs.into_iter().zip(replaced) {
        rewriter.replace_all_uses(old, new)?;
    }
    rewriter.erase_node(node)?;
    if let Some(pad) = padded_weights {
        let folded = fold(graph, pad)?;
        debug_assert!(folded, "a pad of constant weights folds");
    }
    Ok(())
}

/// `value` padded with zeros after its channels up to `channels`, through
/// a new `Pad` node.
fn padded(graph: &mut Graph, value: ValueId, channels: Dim) -> Result<ValueId, PassError> {
    let ty = graph.value(value).ty();
    let dtype = ty.dtype();
    let added = channels.get().saturating_sub(ty.shape().dims()[CHANNEL_AXIS].get());
    let axes = (0..ty.shape().rank().get())
        .map(|axis| {
            let end = if axis == CHANNEL_AXIS { added } else { 0 };
            AxisPadding { begin: Padding::new(0), end: Padding::new(end) }
        })
        .collect();
    let mut rewriter = graph.rewriter();
    let zero = rewriter.add_constant(HostTensor::zero(dtype));
    let attrs = PadAttrs { mode: PadMode::Constant, axes };
    let outputs =
        rewriter.add_node(Op::Pad(attrs), vec![value, zero]).map_err(RewriteError::from)?;
    Ok(outputs[0])
}
