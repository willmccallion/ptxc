//! `RewriteRule`: a named pattern, template and guard, held as data.

use super::grids::GridGuard;
use super::pattern::{Bindings, Capture, Pattern};
use super::producers::{is_last_axis_mean, producer_op, repeats_heads};
use super::template::Template;
use ptxc_core::convert::f64_to_f32;
use ptxc_core::float::{Bf16, F16};
use ptxc_core::{DType, TensorData};
use ptxc_graph::{
    AttentionLayout, F32Attr, Graph, Op, Orientation, Presence, SoftmaxKind, Use, ValueDef, ValueId,
};

/// A rewrite: where `lhs` matches and `guard` holds, the matched value's
/// readers read `rhs` instead.
///
/// Rules are data rather than closures, so another engine, such as an
/// e-graph's, can apply the same rule sets.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct RewriteRule {
    /// The rule's name, which the engine reports when it applies.
    pub(crate) name: &'static str,
    /// What it matches.
    pub(crate) lhs: Pattern,
    /// What the match is replaced with.
    pub(crate) rhs: Template,
    /// What must hold of the match besides its shape.
    pub(crate) guard: Guard,
}

/// A condition on a match's values, beyond the ops the pattern names.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Guard {
    /// The two values have the same type.
    SameType(Capture, Capture),
    /// The value is a transpose that leaves every axis in place.
    IdentityTranspose(Capture),
    /// The two values have the same element type.
    SameElementType(Capture, Capture),
    /// The value is read by one node, and is no graph output.
    SoleReader(Capture),
    /// The value is a constant whose every element is `Fill`'s.
    Filled(Capture, Fill),
    /// The value is a float constant whose every element is the real
    /// number rounded to its element type, as an exporter writes a
    /// formula's constant in the model's type.
    Rounds(Capture, Real),
    /// The value is a `Gemm` reading `A` and `B` in these orientations
    /// that scales neither its product nor `C`: alpha is 1, and so is beta
    /// if it reads `C`.
    UnscaledGemm {
        /// The `Gemm`'s output.
        gemm: Capture,
        /// How it reads `A`.
        a: Orientation,
        /// How it reads `B`.
        b: Orientation,
    },
    /// The value is a `Softmax` over its last axis.
    LastAxisSoftmax(Capture),
    /// The value's elements are f16 or bf16, which tensor cores multiply.
    HalfPrecision(Capture),
    /// The value's elements are f32 or bf16, whose range holds any sum of
    /// products by 8-bit integers a float one of the same terms is near.
    WideRange(Capture),
    /// The value is a `Gather` along its first operand's first axis.
    GathersRows(Capture),
    /// The value is a transpose by this permutation.
    Transposes(Capture, &'static [usize]),
    /// The value is an `Attention` of 4-D operands with no past or present
    /// key and value, no lengths and no extra output.
    PlainHeadsAttention(Capture),
    /// The value has this element type.
    ElementType(Capture, DType),
    /// The value is a `ReduceMean` over its operand's last axis alone, which
    /// it keeps.
    LastAxisMean(Capture),
    /// `repeated`, `(batch, heads * n, sequence, size)`, holds each of the
    /// heads of `heads`, `(batch, heads, sequence, size)`, `n` times in a
    /// row, by a reshape, an expand and a reshape.
    RepeatsHeads {
        /// The heads, once each.
        heads: Capture,
        /// The heads, repeated.
        repeated: Capture,
    },
    /// A condition on the grids of quantization nodes.
    Grid(GridGuard),
    /// Every guard holds.
    All(Vec<Self>),
}

/// A real number a constant is compared with, held as its `f64` bits so
/// guards stay `Eq`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Real(u64);

impl Real {
    /// `value`.
    pub(crate) const fn new(value: f64) -> Self {
        Self(value.to_bits())
    }

    const fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// A constant's every element, for `Guard::Filled`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fill {
    /// Zero of either sign.
    Zero,
    /// One.
    One,
}

impl Guard {
    /// Whether the guard holds of `bindings` in `graph`. A capture the
    /// pattern did not bind fails it.
    pub(crate) fn holds(&self, graph: &Graph, bindings: &Bindings) -> bool {
        let value = |capture: &Capture| bindings.get(capture).copied();
        match self {
            Self::SameType(a, b) => match (value(a), value(b)) {
                (Some(a), Some(b)) => graph.value(a).ty() == graph.value(b).ty(),
                _ => false,
            },
            Self::IdentityTranspose(capture) => {
                value(capture).is_some_and(|transposed| is_identity_transpose(graph, transposed))
            }
            Self::SameElementType(a, b) => match (value(a), value(b)) {
                (Some(a), Some(b)) => graph.value(a).ty().dtype() == graph.value(b).ty().dtype(),
                _ => false,
            },
            Self::SoleReader(capture) => {
                value(capture).is_some_and(|read| matches!(graph.uses(read), [Use::Operand { .. }]))
            }
            Self::Filled(capture, fill) => value(capture).is_some_and(|constant| {
                let ValueDef::Constant(id) = graph.value(constant).def() else { return false };
                is_filled(graph.constant(id).data(), *fill)
            }),
            Self::Rounds(capture, real) => value(capture).is_some_and(|constant| {
                let ValueDef::Constant(id) = graph.value(constant).def() else { return false };
                is_rounded(graph.constant(id).data(), *real)
            }),
            Self::UnscaledGemm { gemm, a, b } => {
                value(gemm).is_some_and(|product| is_unscaled_gemm(graph, product, [*a, *b]))
            }
            Self::LastAxisSoftmax(capture) => {
                value(capture).is_some_and(|softmax| is_last_axis_softmax(graph, softmax))
            }
            Self::HalfPrecision(capture) => value(capture).is_some_and(|half| {
                matches!(graph.value(half).ty().dtype(), DType::F16 | DType::Bf16)
            }),
            Self::WideRange(capture) => value(capture).is_some_and(|wide| {
                matches!(graph.value(wide).ty().dtype(), DType::F32 | DType::Bf16)
            }),
            Self::GathersRows(capture) => value(capture).is_some_and(|gathered| {
                matches!(producer_op(graph, gathered), Some(Op::Gather(axis)) if axis.index() == 0)
            }),
            Self::Transposes(capture, permutation) => value(capture)
                .is_some_and(|transposed| is_transpose_by(graph, transposed, permutation)),
            Self::PlainHeadsAttention(capture) => {
                value(capture).is_some_and(|attended| is_plain_heads(graph, attended))
            }
            Self::ElementType(capture, dtype) => {
                value(capture).is_some_and(|typed| graph.value(typed).ty().dtype() == *dtype)
            }
            Self::LastAxisMean(capture) => {
                value(capture).is_some_and(|mean| is_last_axis_mean(graph, mean))
            }
            Self::RepeatsHeads { heads, repeated } => match (value(heads), value(repeated)) {
                (Some(heads), Some(repeated)) => repeats_heads(graph, heads, repeated),
                _ => false,
            },
            Self::Grid(grid) => grid.holds(graph, bindings),
            Self::All(guards) => guards.iter().all(|guard| guard.holds(graph, bindings)),
        }
    }
}

/// Whether every element of `data` is `fill`. FP8 and bool, on which no
/// arithmetic is defined, never are.
fn is_filled(data: &TensorData, fill: Fill) -> bool {
    let float = |bits: u32, sign: u32, one: u32| match fill {
        Fill::Zero => bits & !sign == 0,
        Fill::One => bits == one,
    };
    let integer = |value: i64| value == i64::from(fill == Fill::One);
    match data {
        TensorData::F32(v) => v.iter().all(|x| float(x.to_bits(), 1 << 31, 1.0_f32.to_bits())),
        TensorData::F16(v) => {
            let one = u32::from(F16::from_f32(1.0).to_bits());
            v.iter().all(|x| float(u32::from(x.to_bits()), 1 << 15, one))
        }
        TensorData::Bf16(v) => {
            let one = u32::from(Bf16::from_f32(1.0).to_bits());
            v.iter().all(|x| float(u32::from(x.to_bits()), 1 << 15, one))
        }
        TensorData::I4(v) => v.iter().all(|x| integer(i64::from(x.get()))),
        TensorData::I8(v) => v.iter().all(|&x| integer(i64::from(x))),
        TensorData::U8(v) => v.iter().all(|&x| integer(i64::from(x))),
        TensorData::I32(v) => v.iter().all(|&x| integer(i64::from(x))),
        TensorData::I64(v) => v.iter().all(|&x| integer(x)),
        TensorData::F8E4M3Fn(_) | TensorData::F8E5M2(_) | TensorData::Bool(_) => false,
    }
}

/// Whether every element of the float `data` is `real` rounded to nearest,
/// ties to even, in its type.
fn is_rounded(data: &TensorData, real: Real) -> bool {
    let real = real.get();
    match data {
        TensorData::F32(v) => v.iter().all(|x| x.to_bits() == f64_to_f32(real).to_bits()),
        TensorData::F16(v) => v.iter().all(|x| x.to_bits() == F16::from_f64(real).to_bits()),
        TensorData::Bf16(v) => v.iter().all(|x| x.to_bits() == Bf16::from_f64(real).to_bits()),
        TensorData::F8E4M3Fn(_)
        | TensorData::F8E5M2(_)
        | TensorData::I4(_)
        | TensorData::I8(_)
        | TensorData::U8(_)
        | TensorData::I32(_)
        | TensorData::I64(_)
        | TensorData::Bool(_) => false,
    }
}

/// Whether `value` is the output of a transpose by `permutation`.
fn is_transpose_by(graph: &Graph, value: ValueId, permutation: &[usize]) -> bool {
    let Some(Op::Transpose(attrs)) = producer_op(graph, value) else { return false };
    attrs.permutation.iter().map(|axis| axis.index()).eq(permutation.iter().copied())
}

/// Whether `value` is the output of attention of 4-D operands in the heads
/// layout and nothing else.
fn is_plain_heads(graph: &Graph, value: ValueId) -> bool {
    let Some(Op::Attention(attrs)) = producer_op(graph, value) else { return false };
    attrs.layout == AttentionLayout::Heads
        && attrs.past == Presence::Absent
        && attrs.present == Presence::Absent
        && attrs.nonpad_lengths == Presence::Absent
        && attrs.qk_output.is_none()
}

/// Whether `value` is the output of a transpose that keeps every axis.
fn is_identity_transpose(graph: &Graph, value: ValueId) -> bool {
    let node = graph.producer(value).and_then(|node| graph.node(node));
    node.is_some_and(|node| match node.op() {
        Op::Transpose(attrs) => {
            attrs.permutation.iter().enumerate().all(|(position, axis)| axis.index() == position)
        }
        _ => false,
    })
}

/// Whether `value` is the output of a `Softmax` over its last axis.
fn is_last_axis_softmax(graph: &Graph, value: ValueId) -> bool {
    let Some(node) = graph.producer(value).and_then(|node| graph.node(node)) else { return false };
    let Op::Softmax(attrs) = node.op() else { return false };
    let rank = graph.value(value).ty().shape().dims().len();
    attrs.kind == SoftmaxKind::Softmax && attrs.axis.index() + 1 == rank
}

/// Whether `value` is the output of a `Gemm` reading its operands in
/// `orientations`, with alpha 1 and, if it reads `C`, beta 1.
fn is_unscaled_gemm(graph: &Graph, value: ValueId, orientations: [Orientation; 2]) -> bool {
    let Some(node) = graph.producer(value).and_then(|node| graph.node(node)) else { return false };
    let Op::Gemm(attrs) = node.op() else { return false };
    let one = F32Attr::new(1.0);
    let reads_c = node.operands().len() == 3;
    [attrs.a, attrs.b] == orientations && attrs.alpha == one && (!reads_c || attrs.beta == one)
}
