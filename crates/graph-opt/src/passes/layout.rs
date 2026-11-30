//! The layout pass: convolution chains stored channels-last (D92), so a
//! convolution's tiles copy runs of channels, as cuDNN's NHWC kernels read
//! them.

use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::Idx;
use ptxc_graph::{Graph, Layout, Node, Op, OperandIndex, Use, ValueDef, ValueId};

/// The fewest channels a convolution's output needs to be stored
/// channels-last: one 16-byte run of f16.
const MIN_CHANNELS: u64 = 8;

/// The operand a convolution reads its input at, and its weights.
const INPUT_OPERAND: usize = 0;
const WEIGHTS_OPERAND: usize = 1;

/// Stores convolution chains channels-last.
///
/// Each convolution's output with at least 8 channels, one 16-byte run of
/// f16, is stored so, as is every elementwise, normalisation or pooling
/// value computed from a channels-last value, and the weights of each
/// convolution reading one, where convolutions alone read them. Graph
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
/// enough channels, or the outputs of an op that follows its operands'
/// layout where one of its operands is channels-last.
fn stores_channels_last(graph: &Graph, node: &Node) -> bool {
    match node.op() {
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
