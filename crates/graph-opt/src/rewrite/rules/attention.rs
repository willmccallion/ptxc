//! Attention matching: the chain exports write scaled dot-product attention
//! as, fused into one `Attention` node.

use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};
use ptxc_core::Axis;
use ptxc_graph::{AttentionMask, Op, TransposeAttrs};

const QUERY: Capture = Capture("q");
const KEY_TRANSPOSED: Capture = Capture("kt");
const VALUE: Capture = Capture("v");
const SCALE: Capture = Capture("scale");
const MASK: Capture = Capture("mask");
const SCORES: Capture = Capture("scores");
const SCALED: Capture = Capture("scaled");
const MASKED: Capture = Capture("masked");
const PROBABILITIES: Capture = Capture("probabilities");
const OUTPUT: Capture = Capture("y");

/// The attention rules, as TensorRT's and ONNX Runtime's attention fusions
/// match the same chain: `softmax(Q Kᵀ * scale + mask) V`, the softmax over
/// the keys, becomes one `Attention` of Q, K and V, the scale a constant
/// of one element, with or without the added mask.
///
/// Each intermediate must be read by the chain alone, so fusing it
/// computes nothing twice; the fused op's type rule checks the shapes, and
/// a chain it refuses is left as it is.
pub(crate) fn attention() -> Vec<RewriteRule> {
    vec![
        fused("masked-attention", AttentionMask::Additive),
        fused("attention", AttentionMask::None),
    ]
}

/// The rule `name` for the chain with the mask operand `mask`.
fn fused(name: &'static str, mask: AttentionMask) -> RewriteRule {
    let scores = Pattern::Op {
        op: "matmul",
        operands: vec![Pattern::Any(QUERY), Pattern::Any(KEY_TRANSPOSED)],
        capture: SCORES,
    };
    let scaled =
        Pattern::Op { op: "mul", operands: vec![scores, Pattern::Any(SCALE)], capture: SCALED };
    let mut intermediates = vec![SCORES, SCALED, PROBABILITIES];
    let mut operands = vec![captured(QUERY), key(), captured(VALUE)];
    let normalised = if mask == AttentionMask::Additive {
        intermediates.push(MASKED);
        operands.push(captured(MASK));
        Pattern::Op { op: "add", operands: vec![scaled, Pattern::Any(MASK)], capture: MASKED }
    } else {
        scaled
    };
    let probabilities =
        Pattern::Op { op: "softmax", operands: vec![normalised], capture: PROBABILITIES };
    let lhs = Pattern::Op {
        op: "matmul",
        operands: vec![probabilities, Pattern::Any(VALUE)],
        capture: OUTPUT,
    };
    let rhs = Template::Node { op: OpTemplate::Attention { scale: SCALE, mask }, operands };
    // NOTE: ONNX Runtime fuses attention of any float type. ptxc fuses only
    // half precision, whose fused stage runs on tensor cores; an f32 one
    // runs a thread per row, slower than the unfused chain's products (D117).
    let mut guards = vec![Guard::LastAxisSoftmax(PROBABILITIES), Guard::HalfPrecision(QUERY)];
    guards.extend(intermediates.into_iter().map(Guard::SoleReader));
    RewriteRule { name, lhs, rhs, guard: Guard::All(guards) }
}

/// K, from the `Kᵀ` the chain multiplies by: its last two axes swapped
/// back, which simplification merges into the transpose that made `Kᵀ`.
fn key() -> Template {
    let permutation = [0, 1, 3, 2].map(Axis::new).to_vec();
    Template::Node {
        op: OpTemplate::Exact(Op::Transpose(TransposeAttrs { permutation })),
        operands: vec![captured(KEY_TRANSPOSED)],
    }
}

const fn captured(capture: Capture) -> Template {
    Template::Captured(capture)
}
