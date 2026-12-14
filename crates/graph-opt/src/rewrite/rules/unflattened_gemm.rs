//! A `Gemm` between reshapes that flatten its input's leading axes and
//! restore them, rewritten as the batched `MatMul` it computes.

use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};
use ptxc_core::Axis;
use ptxc_graph::{BinaryOp, Op, Orientation, TransposeAttrs};

const X: Capture = Capture("x");
const FLAT: Capture = Capture("flat");
const WEIGHTS: Capture = Capture("w");
const BIAS: Capture = Capture("c");
const GEMM: Capture = Capture("gemm");
const OUTPUT: Capture = Capture("y");

/// The rules: `reshape(gemm(reshape(x), w[, c]))`, the `Gemm` scaling
/// nothing and reading `x` as given, is `matmul(x', w) [+ c]`, where `x'`
/// is `x` reshaped to the output's leading axes and `x`'s depth, and `w`
/// is transposed first if the `Gemm` transposes it. The flattening and
/// restoring reshapes, copies each, go, and what reads the output can fuse
/// into the product as its epilogue.
// NOTE: ONNX Runtime and TensorRT fuse `MatMul` and `Add` into `Gemm`,
// the other way, as their `Gemm` kernels add `C` themselves. ptxc lowers
// both forms to one product whose epilogue adds the bias, so it unflattens
// the `Gemm` instead, which lets the epilogue take the ops after the
// reshape too. The type rule of `x'`'s reshape refuses any output whose
// leading axes do not hold the product's rows, leaving such a match as it
// is.
pub(crate) fn unflattened_gemm() -> Vec<RewriteRule> {
    [
        (Orientation::AsIs, Bias::Present, "unflattened-gemm-plus-c"),
        (Orientation::AsIs, Bias::Absent, "unflattened-gemm"),
        (Orientation::Transposed, Bias::Present, "unflattened-gemm-transposed-b-plus-c"),
        (Orientation::Transposed, Bias::Absent, "unflattened-gemm-transposed-b"),
    ]
    .into_iter()
    .map(|(weights, bias, name)| unflattened(name, weights, bias))
    .collect()
}

/// Whether the `Gemm` adds `C`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bias {
    Present,
    Absent,
}

/// The rule `name` for a `Gemm` reading `w` in `weights` orientation.
fn unflattened(name: &'static str, weights: Orientation, bias: Bias) -> RewriteRule {
    let flat = Pattern::Op { op: "reshape", operands: vec![Pattern::Any(X)], capture: FLAT };
    let mut gemm_operands = vec![flat, Pattern::Any(WEIGHTS)];
    if bias == Bias::Present {
        gemm_operands.push(Pattern::Any(BIAS));
    }
    let gemm = Pattern::Op { op: "gemm", operands: gemm_operands, capture: GEMM };
    let lhs = Pattern::Op { op: "reshape", operands: vec![gemm], capture: OUTPUT };
    let x = Template::Node {
        op: OpTemplate::ReshapedLike { leading: OUTPUT, last: FLAT },
        operands: vec![Template::Captured(X)],
    };
    let product =
        Template::Node { op: OpTemplate::Exact(Op::MatMul), operands: vec![x, oriented(weights)] };
    let rhs = match bias {
        Bias::Absent => product,
        Bias::Present => Template::Node {
            op: OpTemplate::Exact(Op::Binary(BinaryOp::Add)),
            operands: vec![product, Template::Captured(BIAS)],
        },
    };
    let guard = Guard::All(vec![
        Guard::UnscaledGemm { gemm: GEMM, a: Orientation::AsIs, b: weights },
        Guard::SoleReader(FLAT),
        Guard::SoleReader(GEMM),
    ]);
    RewriteRule { name, lhs, rhs, guard }
}

/// The weights as the product reads them: transposed back if the `Gemm`
/// read them transposed.
fn oriented(weights: Orientation) -> Template {
    match weights {
        Orientation::AsIs => Template::Captured(WEIGHTS),
        Orientation::Transposed => Template::Node {
            op: OpTemplate::Exact(Op::Transpose(TransposeAttrs {
                permutation: vec![Axis::new(1), Axis::new(0)],
            })),
            operands: vec![Template::Captured(WEIGHTS)],
        },
    }
}
