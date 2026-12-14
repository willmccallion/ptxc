//! GELU written out as its tanh approximation, recognised as one op.

use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, Real, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};
use ptxc_graph::{Activation, GeluApproximation, Op};
use std::f64::consts::{FRAC_2_SQRT_PI, SQRT_2};

const X: Capture = Capture("x");
const HALF: Capture = Capture("half");
const THREE: Capture = Capture("three");
const CUBIC: Capture = Capture("cubic");
const SCALE: Capture = Capture("scale");
const ONE: Capture = Capture("one");
const OUTPUT: Capture = Capture("y");

/// The coefficient of `x^3` in GELU's tanh approximation.
const CUBIC_COEFFICIENT: f64 = 0.044_715;

/// `sqrt(2 / pi)`, by which the approximation scales its tanh's argument.
const SQRT_2_OVER_PI: f64 = FRAC_2_SQRT_PI / SQRT_2;

/// The rule rewriting `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 *
/// x^3)))`, written with `Pow`, as GPT-2's `NewGELUActivation` exports, to
/// ONNX's `Gelu` with `approximate="tanh"`, which fuses into the product
/// before it as erf GELU does. Each operand pair may come in either order.
// NOTE: the model's constants are the exact ones rounded to its type, and
// its graph rounds each step to that type; `Gelu` computes the formula with
// the exact constants, as ONNX defines it, so an f16 model's result moves
// by at most its own rounding.
pub(crate) fn gelu_tanh() -> RewriteRule {
    let half_x = product(Pattern::Any(X), Pattern::Constant(HALF), "half_x");
    let cube = Pattern::Op {
        op: "pow",
        operands: vec![Pattern::Any(X), Pattern::Constant(THREE)],
        capture: Capture("cube"),
    };
    let polynomial = sum(Pattern::Any(X), product(cube, Pattern::Constant(CUBIC), "cubed"), "poly");
    let argument = product(polynomial, Pattern::Constant(SCALE), "argument");
    let tanh = Pattern::Op { op: "tanh", operands: vec![argument], capture: Capture("tanh") };
    let lhs = product(half_x, sum(tanh, Pattern::Constant(ONE), "one_plus"), OUTPUT.0);
    let guard = Guard::All(vec![
        Guard::Rounds(HALF, Real::new(0.5)),
        Guard::Rounds(THREE, Real::new(3.0)),
        Guard::Rounds(CUBIC, Real::new(CUBIC_COEFFICIENT)),
        Guard::Rounds(SCALE, Real::new(SQRT_2_OVER_PI)),
        Guard::Rounds(ONE, Real::new(1.0)),
        Guard::SameType(X, OUTPUT),
    ]);
    let gelu = Op::Activation(Activation::Gelu(GeluApproximation::Tanh));
    let rhs = Template::Node { op: OpTemplate::Exact(gelu), operands: vec![Template::Captured(X)] };
    RewriteRule { name: "gelu-tanh", lhs, rhs, guard }
}

fn product(a: Pattern, b: Pattern, capture: &'static str) -> Pattern {
    commutative("mul", a, b, capture)
}

fn sum(a: Pattern, b: Pattern, capture: &'static str) -> Pattern {
    commutative("add", a, b, capture)
}

fn commutative(op: &'static str, a: Pattern, b: Pattern, capture: &'static str) -> Pattern {
    Pattern::Commutative { op, operands: Box::new([a, b]), capture: Capture(capture) }
}
