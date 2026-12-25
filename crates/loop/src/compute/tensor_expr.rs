//! `TensorExpr`: the scalar computation for one output element.

use super::iter_var::IterVarId;
use super::scalar::Scalar;
use super::scalar_op::{ArgKind, BinaryOp, ReduceOp, TieBreak, UnaryOp};
use crate::expr::ExprId;
use ptxc_core::DType;
use ptxc_core::float::Overflow;

ptxc_core::define_index!(
    /// An input tensor of a compute definition.
    pub TensorParamId
);

/// The value of one output element, in terms of the iteration variables.
/// Index arithmetic stays in the `ExprArena` (D4): a load's index is a list
/// of index expressions, one per axis of the tensor.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum TensorExpr {
    /// An element of an input tensor, or its padding where the index lies
    /// outside it, as Halide's `BoundaryConditions::constant_exterior`
    /// reads a function.
    Load {
        /// The tensor.
        tensor: TensorParamId,
        /// One index per axis.
        index: Vec<ExprId>,
        /// The value read where `index` lies outside the tensor, of its
        /// element type: a window's padding. Without it the index lies
        /// inside wherever the load runs, which `ComputeBuilder::finish`
        /// checks.
        padding: Option<Scalar>,
    },
    /// A constant.
    Const(Scalar),
    /// An index expression's value as an integer of `dtype`, wrapping, as
    /// TVM's compute expressions read their iteration variables.
    Index {
        /// The index, over variables in scope.
        index: ExprId,
        /// The integer type it becomes.
        dtype: DType,
    },
    /// An operation on one value.
    Unary(UnaryOp, Box<Self>),
    /// An operation on two values of one type.
    Binary(BinaryOp, Box<Self>, Box<Self>),
    /// A conversion to another element type.
    Cast {
        /// The element type converted to.
        to: DType,
        /// What an out-of-range value becomes, for FP8 targets.
        overflow: Overflow,
        /// The value converted.
        value: Box<Self>,
    },
    /// `then` where `condition` holds, `otherwise` elsewhere.
    Select {
        /// A boolean.
        condition: Box<Self>,
        /// The value where it is true.
        then: Box<Self>,
        /// The value where it is false.
        otherwise: Box<Self>,
    },
    /// `body` combined over every value of the reduction axes.
    Reduce {
        /// How values combine.
        op: ReduceOp,
        /// The reduction axes, each used by no other reduction.
        axes: Vec<IterVarId>,
        /// The value reduced, which may read the axes.
        body: Box<Self>,
    },
    /// The position along `axis` of `body`'s extreme value, as `i64`.
    ArgReduce {
        /// The extreme sought.
        kind: ArgKind,
        /// Which position wins a tie.
        tie: TieBreak,
        /// The reduction axis.
        axis: IterVarId,
        /// The value compared.
        body: Box<Self>,
    },
    /// `value` weighted by the softmax of `logit` along `axis`, summed:
    /// `sum over k of exp(logit_k - m) * value_k / sum over k of
    /// exp(logit_k - m)`, `m` the largest logit, in f32, over the
    /// positions `k` up to `visible`. Attention's output
    /// is one, its logit a scaled product of query and key and its value an
    /// element of V, computed in one pass as FlashAttention-2's online
    /// softmax does.
    SoftmaxSum {
        /// The axis the softmax runs along, attention's keys.
        axis: IterVarId,
        /// The f32 score of each position along `axis`, which may hold one
        /// `Reduce` over other axes: the product of query and key.
        logit: Box<Self>,
        /// The f32 value each position contributes.
        value: Box<Self>,
        /// The last position along `axis` each output element sees, an
        /// index over the spatial axes, as causal attention lets a query
        /// see its own key and those before it, or one loaded at run time,
        /// as a cache's filled length is; the positions after it weigh
        /// nothing (D119, D162). Every position where `None`.
        visible: Option<ExprId>,
    },
}

impl TensorExpr {
    /// A load of `tensor` at `index`, which lies inside it wherever the
    /// load runs.
    pub const fn load(tensor: TensorParamId, index: Vec<ExprId>) -> Self {
        Self::Load { tensor, index, padding: None }
    }

    /// The expressions `self` operates on, in order.
    pub fn operands(&self) -> Vec<&Self> {
        match self {
            Self::Load { .. } | Self::Const(_) | Self::Index { .. } => Vec::new(),
            Self::Unary(_, value) | Self::Cast { value, .. } => vec![value],
            Self::Binary(_, lhs, rhs) => vec![lhs, rhs],
            Self::Select { condition, then, otherwise } => vec![condition, then, otherwise],
            Self::Reduce { body, .. } | Self::ArgReduce { body, .. } => vec![body],
            Self::SoftmaxSum { logit, value, .. } => vec![logit, value],
        }
    }

    /// Every index expression `self`'s loads and integer reads read, in
    /// order.
    pub fn indices(&self) -> Vec<ExprId> {
        match self {
            Self::Load { index, .. } => index.clone(),
            Self::Index { index, .. } => vec![*index],
            Self::SoftmaxSum { visible: Some(visible), .. } => {
                let mut indices = vec![*visible];
                indices.extend(self.operands().into_iter().flat_map(Self::indices));
                indices
            }
            _ => self.operands().into_iter().flat_map(Self::indices).collect(),
        }
    }

    /// Every load in `self`, in order.
    pub fn loads(&self) -> Vec<&Self> {
        match self {
            Self::Load { .. } => vec![self],
            _ => self.operands().into_iter().flat_map(Self::loads).collect(),
        }
    }

    /// The one reduction node in `self`, if it holds one (D40): a softmax
    /// sum, not the product in its logit (D111).
    pub fn reduction(&self) -> Option<&Self> {
        match self {
            Self::Reduce { .. } | Self::ArgReduce { .. } | Self::SoftmaxSum { .. } => Some(self),
            Self::Load { .. } | Self::Const(_) | Self::Index { .. } => None,
            Self::Unary(_, value) | Self::Cast { value, .. } => value.reduction(),
            Self::Binary(_, lhs, rhs) => lhs.reduction().or_else(|| rhs.reduction()),
            Self::Select { condition, then, otherwise } => {
                condition.reduction().or_else(|| then.reduction()).or_else(|| otherwise.reduction())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TensorExpr;
    use crate::compute::{BinaryOp, IterVarId, TensorParamId};
    use crate::expr::ExprId;
    use ptxc_core::{DType, Idx};

    fn load(tensor: usize, index: &[usize]) -> TensorExpr {
        let index = index.iter().map(|&part| ExprId::new(part)).collect();
        TensorExpr::load(TensorParamId::new(tensor), index)
    }

    #[test]
    fn indices_are_every_load_s_and_integer_read_s_in_order() {
        let read = TensorExpr::Index { index: ExprId::new(5), dtype: DType::I64 };
        let sum = TensorExpr::Binary(BinaryOp::Add, Box::new(load(0, &[1, 2])), Box::new(read));

        assert_eq!(sum.indices(), [1, 2, 5].map(ExprId::new));
    }

    #[test]
    fn a_causal_softmax_sum_reads_the_last_key_each_element_sees_first() {
        let softmax = |visible| TensorExpr::SoftmaxSum {
            axis: IterVarId::new(0),
            logit: Box::new(load(0, &[1])),
            value: Box::new(load(1, &[2])),
            visible,
        };

        assert_eq!(softmax(None).indices(), [1, 2].map(ExprId::new));
        assert_eq!(softmax(Some(ExprId::new(7))).indices(), [7, 1, 2].map(ExprId::new));
    }
}
