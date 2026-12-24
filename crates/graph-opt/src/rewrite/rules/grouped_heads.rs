//! Attention over repeated key and value heads, rewritten as grouped-query
//! attention over the heads themselves.

use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};

const QUERY: Capture = Capture("q");
const MASK: Capture = Capture("mask");
const ATTENTION: Capture = Capture("y");

/// K and V before their heads are repeated, and after.
const REPEATED: [(Capture, Capture); 2] =
    [(Capture("k"), Capture("k_repeated")), (Capture("v"), Capture("v_repeated"))];

/// The rules. Exports of grouped-query models (Ainslie et al., 2023) repeat
/// each key and value head once for every query head it serves, as
/// Transformers' `repeat_kv` does with an expand between two reshapes, so
/// that plain attention applies. ONNX's `Attention` takes the heads
/// ungrouped, and so does ONNX Runtime's `GroupQueryAttention`: the copies
/// go, and attention reads each head where it is.
pub(crate) fn grouped_heads() -> Vec<RewriteRule> {
    vec![rule("grouped-heads-masked-attention", Some(MASK)), rule("grouped-heads-attention", None)]
}

/// The rule `name` for attention with the mask operand `mask`, if any.
fn rule(name: &'static str, mask: Option<Capture>) -> RewriteRule {
    let mut operands = vec![Pattern::Any(QUERY)];
    operands.extend(REPEATED.map(|(heads, repeated)| repeat(heads, repeated)));
    let mut read = vec![Template::Captured(QUERY)];
    read.extend(REPEATED.map(|(heads, _)| Template::Captured(heads)));
    operands.extend(mask.map(Pattern::Any));
    read.extend(mask.map(Template::Captured));
    let lhs = Pattern::Op { op: "attention", operands, capture: ATTENTION };
    let rhs = Template::Node { op: OpTemplate::Of(ATTENTION), operands: read };
    let mut guards = vec![Guard::PlainHeadsAttention(ATTENTION)];
    guards.extend(REPEATED.map(|(heads, repeated)| Guard::RepeatsHeads { heads, repeated }));
    RewriteRule { name, lhs, rhs, guard: Guard::All(guards) }
}

/// `heads` reshaped, expanded and reshaped into `repeated`.
fn repeat(heads: Capture, repeated: Capture) -> Pattern {
    let [split, copied] = match heads.0 {
        "k" => ["k_split", "k_copied"],
        _ => ["v_split", "v_copied"],
    };
    let unary = |op, operand, capture| Pattern::Op { op, operands: vec![operand], capture };
    let split = unary("reshape", Pattern::Any(heads), Capture(split));
    unary("reshape", unary("expand", split, Capture(copied)), repeated)
}
