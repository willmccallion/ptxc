//! RMS normalisation written out, recognised as one op.

use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, Real, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};
use ptxc_core::DType;

const X: Capture = Capture("x");
const WIDE: Capture = Capture("wide");
const TWO: Capture = Capture("two");
const MEAN: Capture = Capture("mean");
const EPSILON: Capture = Capture("epsilon");
const SCALE: Capture = Capture("scale");
const OUTPUT: Capture = Capture("y");

/// The element types a model is computed in, normalising in f32.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    /// f16 or bf16: `x` is widened, and the quotient rounded back.
    Half,
    /// f32 throughout.
    Single,
}

/// The rules rewriting `scale * (x * 1 / sqrt(mean(x^2) + epsilon))` over the
/// last axis, computed in f32, as Transformers' RMS norms (Zhang and
/// Sennrich, 2019) export, to ONNX's `RMSNormalization`, which lowers as one
/// chain with its mean, as layer norm does (D143).
// NOTE: the written-out graph rounds the quotient to the model's type before
// scaling it; `RMSNormalization` rounds once, after, so a half-precision
// model's result moves by at most its own rounding.
pub(crate) fn rms_norm() -> Vec<RewriteRule> {
    vec![rule("rms-norm-in-half", Model::Half), rule("rms-norm", Model::Single)]
}

fn rule(name: &'static str, model: Model) -> RewriteRule {
    let wide = || match model {
        Model::Half => unary("cast", Pattern::Any(X), WIDE),
        Model::Single => Pattern::Any(X),
    };
    let square = Pattern::Op {
        op: "pow",
        operands: vec![wide(), Pattern::Constant(TWO)],
        capture: Capture("square"),
    };
    let mean = unary("reduce_mean", square, MEAN);
    let steadied = commutative("add", mean, Pattern::Constant(EPSILON), Capture("steadied"));
    let root = unary("sqrt", steadied, Capture("root"));
    let inverse = unary("reciprocal", root, Capture("inverse"));
    let quotient = commutative("mul", wide(), inverse, Capture("quotient"));
    let quotient = match model {
        Model::Half => unary("cast", quotient, Capture("rounded")),
        Model::Single => quotient,
    };
    let lhs = commutative("mul", quotient, Pattern::Any(SCALE), OUTPUT);
    let op = OpTemplate::RmsNorm { epsilon: EPSILON };
    let operands = vec![Template::Captured(X), Template::Captured(SCALE)];
    let mut guards = vec![
        Guard::Rounds(TWO, Real::new(2.0)),
        Guard::LastAxisMean(MEAN),
        Guard::ElementType(MEAN, DType::F32),
        Guard::SameType(X, OUTPUT),
    ];
    if model == Model::Half {
        guards.push(Guard::HalfPrecision(X));
    }
    RewriteRule { name, lhs, rhs: Template::Node { op, operands }, guard: Guard::All(guards) }
}

fn unary(op: &'static str, operand: Pattern, capture: Capture) -> Pattern {
    Pattern::Op { op, operands: vec![operand], capture }
}

fn commutative(op: &'static str, a: Pattern, b: Pattern, capture: Capture) -> Pattern {
    Pattern::Commutative { op, operands: Box::new([a, b]), capture }
}
