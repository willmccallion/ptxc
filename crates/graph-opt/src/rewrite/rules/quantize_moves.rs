//! Quantizations moved before the reshapes and transposes they follow, and
//! quantizations of dequantizations onto their own grid dropped, as
//! TensorRT's Q/DQ propagation moves quantizations across data movement
//! so they meet the compute they fold into.

use crate::rewrite::grids::GridGuard;
use crate::rewrite::pattern::{Capture, Pattern};
use crate::rewrite::rule::{Guard, RewriteRule};
use crate::rewrite::template::{OpTemplate, Template};

const X: Capture = Capture("x");
const MOVED: Capture = Capture("moved");
const DEQUANTIZED: Capture = Capture("dequantized");
const OUTPUT: Capture = Capture("y");

/// The rules moving quantizations:
/// - a per-tensor quantization of a reshape or transpose only it reads is
///   that reshape or transpose of the quantization, which moves a quarter
///   of the bytes and leaves the quantization next to the compute before
///   it, whose epilogue it joins;
/// - a quantization of a dequantization to f32 onto the same grid is the
///   dequantization's input, exactly.
pub(crate) fn quantize_moves() -> Vec<RewriteRule> {
    vec![
        quantized_first("quantize-before-reshape", "reshape"),
        quantized_first("quantize-before-transpose", "transpose"),
        requantized_onto_own_grid(),
    ]
}

/// The rule `name`: `quantize(movement(x))`, the movement of op `movement`
/// read by the quantization alone, is `movement(quantize(x))`.
fn quantized_first(name: &'static str, movement: &'static str) -> RewriteRule {
    let moved = Pattern::Op { op: movement, operands: vec![Pattern::Any(X)], capture: MOVED };
    let lhs = Pattern::Op { op: "quantize", operands: vec![moved], capture: OUTPUT };
    let quantized =
        Template::Node { op: OpTemplate::Of(OUTPUT), operands: vec![Template::Captured(X)] };
    let rhs = Template::Node { op: OpTemplate::Of(MOVED), operands: vec![quantized] };
    let guard = Guard::All(vec![
        Guard::SoleReader(MOVED),
        Guard::Grid(GridGuard::PerTensorQuantization(OUTPUT)),
    ]);
    RewriteRule { name, lhs, rhs, guard }
}

/// `quantize(dequantize(x))` onto `x`'s own grid is `x`.
fn requantized_onto_own_grid() -> RewriteRule {
    let dequantized =
        Pattern::Op { op: "dequantize", operands: vec![Pattern::Any(X)], capture: DEQUANTIZED };
    let lhs = Pattern::Op { op: "quantize", operands: vec![dequantized], capture: OUTPUT };
    let guard = Guard::All(vec![
        Guard::Grid(GridGuard::RoundTrip { dequantized: DEQUANTIZED, quantized: OUTPUT }),
        Guard::SameType(X, OUTPUT),
    ]);
    RewriteRule { name: "quantize-of-dequantize", lhs, rhs: Template::Captured(X), guard }
}
