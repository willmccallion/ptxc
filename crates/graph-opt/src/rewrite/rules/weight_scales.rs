//! The scales of 8-bit weights applied to what reads the weights, so a
//! weights-only model multiplies by its weights as they are stored.

use crate::rewrite::grids::GridGuard;
use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, RewriteRule};
use crate::rewrite::template::{OpTemplate, ScaledAxis, Template};
use ptxc_graph::{BinaryOp, Op};

const X: Capture = Capture("x");
const WEIGHTS: Capture = Capture("w");
const INDICES: Capture = Capture("indices");
const DEQUANTIZED: Capture = Capture("dequantized");
const OUTPUT: Capture = Capture("y");

/// The rules moving the scales of 8-bit weights with zero points of zero
/// (D171):
/// - a transpose of dequantized constant weights is a dequantization of the
///   transposed weights;
/// - `matmul(x, dequantize(w))`, one scale for each output channel, is
///   `matmul(x, cast(w)) * scales`, each sum scaled once;
/// - `gather(dequantize(w), indices)`, one scale for each row, is
///   `cast(gather(w, indices)) * gather(scales, indices)`, which reads only
///   the rows gathered.
// NOTE: ONNX rounds each dequantized weight to its float type, then the
// product. Here the weights are exact, as every 8-bit integer is in bf16,
// and the product is rounded twice, once before its scale and once after.
pub(crate) fn weight_scales() -> Vec<RewriteRule> {
    vec![transposed_first(), scaled_after_matmul(), scaled_after_gather()]
}

/// `transpose(dequantize(w))` of constant `w` is `dequantize(transpose(w))`,
/// on a grid varying along where the transpose moves its axis.
fn transposed_first() -> RewriteRule {
    let lhs = Pattern::Op {
        op: "transpose",
        operands: vec![dequantized(Pattern::Constant(WEIGHTS))],
        capture: OUTPUT,
    };
    let transposed =
        Template::Node { op: OpTemplate::Of(OUTPUT), operands: vec![Template::Captured(WEIGHTS)] };
    let dequantize =
        OpTemplate::DequantizedTransposed { dequantized: DEQUANTIZED, transposed: OUTPUT };
    let rhs = Template::Node { op: dequantize, operands: vec![transposed] };
    RewriteRule { name: "transpose-before-dequantize", lhs, rhs, guard: Guard::All(Vec::new()) }
}

/// `matmul(x, dequantize(w))` is `matmul(x, cast(w)) * scales`.
fn scaled_after_matmul() -> RewriteRule {
    let lhs = Pattern::Op {
        op: "matmul",
        operands: vec![Pattern::Any(X), dequantized(Pattern::Any(WEIGHTS))],
        capture: OUTPUT,
    };
    let product = Template::Node {
        op: OpTemplate::Of(OUTPUT),
        operands: vec![Template::Captured(X), unscaled(Template::Captured(WEIGHTS))],
    };
    let scales = Template::Scales { of: DEQUANTIZED, along: ScaledAxis::Last };
    let guard =
        Guard::All(vec![Guard::Grid(GridGuard::ByteElements(WEIGHTS)), Guard::WideRange(OUTPUT)]);
    RewriteRule { name: "scale-after-matmul", lhs, rhs: times(product, scales), guard }
}

/// `gather(dequantize(w), indices)` of whole rows is `cast(gather(w,
/// indices)) * gather(scales, indices)`.
fn scaled_after_gather() -> RewriteRule {
    let lhs = Pattern::Op {
        op: "gather",
        operands: vec![dequantized(Pattern::Any(WEIGHTS)), Pattern::Any(INDICES)],
        capture: OUTPUT,
    };
    let gathered = |rows| Template::Node {
        op: OpTemplate::Of(OUTPUT),
        operands: vec![rows, Template::Captured(INDICES)],
    };
    let scales = Template::Scales { of: DEQUANTIZED, along: ScaledAxis::First };
    let rows = unscaled(gathered(Template::Captured(WEIGHTS)));
    let guard =
        Guard::All(vec![Guard::Grid(GridGuard::ByteElements(WEIGHTS)), Guard::GathersRows(OUTPUT)]);
    RewriteRule { name: "scale-after-gather", lhs, rhs: times(rows, gathered(scales)), guard }
}

/// A dequantization of what `quantized` matches.
fn dequantized(quantized: Pattern) -> Pattern {
    Pattern::Op { op: "dequantize", operands: vec![quantized], capture: DEQUANTIZED }
}

/// `quantized` in the type it is dequantized to, off its grid.
fn unscaled(quantized: Template) -> Template {
    Template::Node { op: OpTemplate::CastLike(DEQUANTIZED), operands: vec![quantized] }
}

fn times(a: Template, b: Template) -> Template {
    Template::Node { op: OpTemplate::Exact(Op::Binary(BinaryOp::Mul)), operands: vec![a, b] }
}
