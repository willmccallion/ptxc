//! The layout pass: convolution chains stored channels-last (D92), so a
//! convolution's tiles copy runs of channels, as cuDNN's NHWC kernels read
//! them.

use super::{INPUT_OPERAND, RUN_BYTES, WEIGHTS_OPERAND};
use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::{ElementCount, Idx};
use ptxc_graph::{Graph, Layout, Node, Op, OperandIndex, Use, ValueDef, ValueId};

/// The fewest channels a convolution's output needs to be stored
/// channels-last: one 16-byte run of f16.
const MIN_CHANNELS: u64 = 8;

/// Stores convolution chains channels-last.
///
/// Each convolution's output with at least 8 channels, one 16-byte run of
/// f16, is stored so, as is every elementwise, normalisation or pooling
/// value computed from a channels-last value, every pad read only as
/// convolutions' inputs whose channels at a position fill whole runs of a
/// tile's copies, and the weights of each convolution reading a
/// channels-last input, where convolutions alone read them. Graph
/// inputs and outputs keep their layouts, so the runtime has nothing to
/// rearrange on the host; a node computes the same values in any layout.
// NOTE: TVM's ConvertLayout and TensorRT choose a layout per convolution by
// cost and insert transposes at the boundaries. ptxc's ops read and write
// any layout (D92), so a boundary is just a value whose reader stores
// another layout; the choice here is the one cuDNN's channels-last makes.
#[derive(Clone, Copy, Debug)]
pub struct ChooseLayouts;

impl Pass for ChooseLayouts {
    fn name(&self) -> &'static str {
        "layout"
    }

    fn run(&self, graph: &mut Graph) -> Result<PassReport, PassError> {
        let mut changed = false;
        for node in graph.topological_order()? {
            let Some(contents) = graph.node(node) else { continue };
            if !stores_channels_last(graph, contents) {
                continue;
            }
            let outputs: Vec<ValueId> = contents.outputs().iter().copied().collect();
            for value in outputs {
                changed |= store_channels_last(graph, value);
            }
        }
        for weights in convolution_weights(graph) {
            changed |= store_channels_last(graph, weights);
        }
        Ok(PassReport { changed })
    }
}

/// Stores `value` channels-last unless it is a graph output or already so;
/// whether it changed.
fn store_channels_last(graph: &mut Graph, value: ValueId) -> bool {
    let is_output = graph.uses(value).iter().any(|usage| matches!(usage, Use::GraphOutput(_)));
    if is_output || graph.value(value).ty().layout() == Layout::ChannelsLast {
        return false;
    }
    graph.set_layout(value, Layout::ChannelsLast);
    true
}

/// Whether `node`'s outputs are stored channels-last: a convolution's with
/// enough channels, the outputs of an op that follows its operands' layout
/// where one of its operands is channels-last, or a pad's that only
/// convolutions read as their input: it writes every element, so writing
/// them in its readers' layout costs nothing.
fn stores_channels_last(graph: &Graph, node: &Node) -> bool {
    match node.op() {
        Op::Pad(_) => node.outputs().iter().all(|&output| feeds_convolutions(graph, output)),
        Op::Conv(_) | Op::QConv(_) => node.outputs().iter().any(|&output| {
            let dims = graph.value(output).ty().shape().dims();
            dims.get(1).is_some_and(|channels| channels.get() >= MIN_CHANNELS)
        }),
        op if follows_operands(op) => node
            .operands()
            .iter()
            .any(|&operand| graph.value(operand).ty().layout() == Layout::ChannelsLast),
        _ => false,
    }
}

/// Whether `value` is read, and only as convolutions' inputs, with its
/// channels at a position filling whole runs of the shortest asynchronous
/// copy, so the convolutions' tiles copy them in runs once stored
/// channels-last.
fn feeds_convolutions(graph: &Graph, value: ValueId) -> bool {
    let ty = graph.value(value).ty();
    let bytes = ty
        .shape()
        .dims()
        .get(1)
        .and_then(|channels| ElementCount::new(channels.get()).in_bytes(ty.dtype()).ok());
    let fills_runs = bytes.is_some_and(|bytes| bytes.get().is_multiple_of(RUN_BYTES[0]));
    let uses = graph.uses(value);
    let as_input = |usage: &Use| match *usage {
        Use::Operand { node, index } => {
            let convolution = |node: &Node| matches!(node.op(), Op::Conv(_) | Op::QConv(_));
            index == OperandIndex::new(INPUT_OPERAND) && graph.node(node).is_some_and(convolution)
        }
        Use::GraphOutput(_) => false,
    };
    fills_runs && !uses.is_empty() && uses.iter().all(as_input)
}

/// Whether `op` computes each element from its operands' elements at the
/// same batch and channel, so its output is best stored as they are.
const fn follows_operands(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_)
            | Op::Binary(_)
            | Op::Variadic(_)
            | Op::Where
            | Op::Cast(_)
            | Op::Activation(_)
            | Op::Clip
            | Op::PRelu
            | Op::Pool(_)
            | Op::GlobalPool(_)
            | Op::BatchNorm(_)
            | Op::Quantize(_)
            | Op::Dequantize(_)
    )
}

/// The constant weights of convolutions reading a channels-last input,
/// each read only as a convolution's weights, as cuDNN's NHWC kernels take
/// them: KRSC.
fn convolution_weights(graph: &Graph) -> Vec<ValueId> {
    let mut found = Vec::new();
    for (_, node) in graph.nodes() {
        if !matches!(node.op(), Op::Conv(_) | Op::QConv(_)) {
            continue;
        }
        let input = node.operands()[OperandIndex::new(INPUT_OPERAND)];
        let Some(&weights) = node.operands().get(OperandIndex::new(WEIGHTS_OPERAND)) else {
            continue;
        };
        let reads_channels_last = graph.value(input).ty().layout() == Layout::ChannelsLast;
        if reads_channels_last && is_weights_alone(graph, weights) && !found.contains(&weights) {
            found.push(weights);
        }
    }
    found
}

/// Whether `value` is a constant read only as convolutions' weights.
fn is_weights_alone(graph: &Graph, value: ValueId) -> bool {
    let constant = matches!(graph.value(value).def(), ValueDef::Constant(_));
    let as_weights = |usage: &Use| match *usage {
        Use::Operand { node, index } => {
            let convolution = |node: &Node| matches!(node.op(), Op::Conv(_) | Op::QConv(_));
            index == OperandIndex::new(WEIGHTS_OPERAND) && graph.node(node).is_some_and(convolution)
        }
        Use::GraphOutput(_) => false,
    };
    constant && graph.uses(value).iter().all(as_weights)
}
