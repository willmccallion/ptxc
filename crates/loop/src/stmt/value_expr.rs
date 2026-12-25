//! `ValueExpr`: typed scalar computations on data, kept apart from index expressions.

use super::buffer::{Buffer, BufferId};
use super::fragment::FragmentTile;
use crate::compute::{BinaryOp, Scalar, UnaryOp};
use crate::expr::ExprId;
use ptxc_core::float::Overflow;
use ptxc_core::{DType, IndexVec};

/// A scalar computed from buffers and constants. Index arithmetic stays in
/// the kernel's `ExprArena`; data reaches an index only through a kernel's
/// `LoadIndex` (D4).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ValueExpr {
    /// An element of a buffer.
    Load {
        /// The buffer.
        buffer: BufferId,
        /// The element's flat position.
        index: ExprId,
    },
    /// One of the two 4-bit integers an `i8` holds, sign-extended to an
    /// `i8`.
    Int4 {
        /// The `i8`, two integers as `I4::pack` lays them out.
        pair: Box<Self>,
        /// Which of them: 0 for the low half, 1 for the high.
        half: ExprId,
    },
    /// A constant.
    Const(Scalar),
    /// The element of the fragment that the innermost `FragmentEach` over
    /// it is at.
    Element(BufferId),
    /// An index's value as data, such as an arg-reduction's position.
    Index {
        /// The index.
        index: ExprId,
        /// The integer type it becomes.
        dtype: DType,
    },
    /// An operation on one value.
    Unary(UnaryOp, Box<Self>),
    /// An operation on two values of one type.
    Binary(BinaryOp, Box<Self>, Box<Self>),
    /// `lhs * rhs + addend` on f32, rounded once, as IEEE's fused
    /// multiply-add.
    MulAdd {
        /// The first factor.
        lhs: Box<Self>,
        /// The second factor.
        rhs: Box<Self>,
        /// The value added to the product.
        addend: Box<Self>,
    },
    /// A conversion to another element type.
    Cast {
        /// The element type converted to.
        to: DType,
        /// What an out-of-range value becomes, for FP8 targets.
        overflow: Overflow,
        /// The value converted.
        value: Box<Self>,
    },
    /// The element of `tile` beside the one the innermost `FragmentEach`
    /// or `FragmentUpdate` is at: at its row, and at its column where the
    /// tile has more than one. Code generation requires the lane holding
    /// that element to hold this one too.
    Aligned(FragmentTile),
    /// `then` where `condition` holds, `otherwise` elsewhere; both are
    /// evaluated.
    Select {
        /// A boolean.
        condition: Box<Self>,
        /// The value where it is true.
        then: Box<Self>,
        /// The value where it is false.
        otherwise: Box<Self>,
    },
}

impl ValueExpr {
    /// The element type, for a well-typed expression over `buffers`.
    pub fn dtype(&self, buffers: &IndexVec<BufferId, Buffer>) -> DType {
        match self {
            Self::Load { buffer, .. }
            | Self::Element(buffer)
            | Self::Aligned(FragmentTile { buffer, .. }) => buffers[*buffer].dtype.get(),
            Self::Int4 { .. } => DType::I8,
            Self::Const(scalar) => scalar.dtype(),
            Self::Index { dtype, .. } | Self::Cast { to: dtype, .. } => *dtype,
            Self::Unary(UnaryOp::Not | UnaryOp::IsNaN | UnaryOp::IsInf(_), _) => DType::Bool,
            Self::Unary(_, value) => value.dtype(buffers),
            Self::Binary(op, lhs, _) => {
                if is_predicate(*op) {
                    DType::Bool
                } else {
                    lhs.dtype(buffers)
                }
            }
            Self::MulAdd { addend, .. } => addend.dtype(buffers),
            Self::Select { then, .. } => then.dtype(buffers),
        }
    }

    /// Every load in the expression: its buffer and index.
    pub fn loads(&self) -> Vec<(BufferId, ExprId)> {
        match self {
            Self::Load { buffer, index } => vec![(*buffer, *index)],
            Self::Const(_) | Self::Index { .. } | Self::Element(_) | Self::Aligned(_) => Vec::new(),
            Self::Unary(_, value) | Self::Cast { value, .. } | Self::Int4 { pair: value, .. } => {
                value.loads()
            }
            Self::Binary(_, lhs, rhs) => {
                [lhs, rhs].iter().flat_map(|operand| operand.loads()).collect()
            }
            Self::Select { condition: first, then: second, otherwise: third }
            | Self::MulAdd { lhs: first, rhs: second, addend: third } => {
                [first, second, third].iter().flat_map(|operand| operand.loads()).collect()
            }
        }
    }

    /// Whether the expression loads from `buffer` anywhere in it.
    pub fn reads(&self, buffer: BufferId) -> bool {
        match self {
            Self::Load { buffer: read, .. }
            | Self::Element(read)
            | Self::Aligned(FragmentTile { buffer: read, .. }) => *read == buffer,
            Self::Const(_) | Self::Index { .. } => false,
            Self::Unary(_, value) | Self::Cast { value, .. } | Self::Int4 { pair: value, .. } => {
                value.reads(buffer)
            }
            Self::Binary(_, lhs, rhs) => lhs.reads(buffer) || rhs.reads(buffer),
            Self::Select { condition: first, then: second, otherwise: third }
            | Self::MulAdd { lhs: first, rhs: second, addend: third } => {
                first.reads(buffer) || second.reads(buffer) || third.reads(buffer)
            }
        }
    }
}

/// Whether `op` gives a boolean whatever its operands are.
pub(crate) const fn is_predicate(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Equal
            | BinaryOp::Less
            | BinaryOp::LessOrEqual
            | BinaryOp::Greater
            | BinaryOp::GreaterOrEqual
            | BinaryOp::And
            | BinaryOp::Or
            | BinaryOp::Xor
    )
}
