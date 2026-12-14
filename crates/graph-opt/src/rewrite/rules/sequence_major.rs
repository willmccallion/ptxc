//! Attention whose operands and output are transposed between the heads
//! and sequence-major layouts, rewritten as attention in the latter.

use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};
use ptxc_graph::AttentionMask;

const MASK: Capture = Capture("mask");
const ATTENTION: Capture = Capture("attention");
const OUTPUT: Capture = Capture("y");

/// The transpose between `(batch, sequence, heads, size)` and `(batch,
/// heads, sequence, size)`, either way.
const SWAP_SEQUENCE_AND_HEADS: &[usize] = &[0, 2, 1, 3];

/// Q, K and V in the sequence-major layout, and their transposes to heads.
const OPERANDS: [(Capture, Capture); 3] = [
    (Capture("q"), Capture("q_heads")),
    (Capture("k"), Capture("k_heads")),
    (Capture("v"), Capture("v_heads")),
];

/// The rules, as TensorRT's and ONNX Runtime's multi-head attention fusions
/// take the same chain: attention of Q, K and V each transposed from
/// `(batch, sequence, heads, size)`, its output transposed back, is
/// attention in that sequence-major layout, which reads and writes the
/// untransposed tensors itself. The transposes, a kernel each, go; the
/// reshapes splitting and merging heads around them are views (D131).
///
/// Each intermediate must be read by the chain alone, so the rewrite
/// computes nothing twice.
pub(crate) fn sequence_major() -> Vec<RewriteRule> {
    vec![
        rule("sequence-major-masked-attention", AttentionMask::Additive),
        rule("sequence-major-attention", AttentionMask::None),
    ]
}

/// The rule `name` for attention with the mask operand `mask`.
fn rule(name: &'static str, mask: AttentionMask) -> RewriteRule {
    let mut operands: Vec<Pattern> =
        OPERANDS.iter().map(|&(operand, heads)| transposed(Pattern::Any(operand), heads)).collect();
    let mut untransposed: Vec<Template> =
        OPERANDS.iter().map(|&(operand, _)| Template::Captured(operand)).collect();
    if mask == AttentionMask::Additive {
        operands.push(Pattern::Any(MASK));
        untransposed.push(Template::Captured(MASK));
    }
    let attention = Pattern::Op { op: "attention", operands, capture: ATTENTION };
    let lhs = transposed(attention, OUTPUT);
    let op = OpTemplate::SequenceMajor { attention: ATTENTION };
    let rhs = Template::Node { op, operands: untransposed };
    let mut guards = vec![
        Guard::PlainHeadsAttention(ATTENTION),
        Guard::SoleReader(ATTENTION),
        Guard::Transposes(OUTPUT, SWAP_SEQUENCE_AND_HEADS),
    ];
    for (_, heads) in OPERANDS {
        guards
            .extend([Guard::Transposes(heads, SWAP_SEQUENCE_AND_HEADS), Guard::SoleReader(heads)]);
    }
    RewriteRule { name, lhs, rhs, guard: Guard::All(guards) }
}

/// `value` transposed, bound to `capture`.
fn transposed(value: Pattern, capture: Capture) -> Pattern {
    Pattern::Op { op: "transpose", operands: vec![value], capture }
}
