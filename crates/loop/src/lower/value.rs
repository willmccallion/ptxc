//! A definition's scalar expressions as kernel values, each load from where
//! the kernel holds what it reads.

use super::context::Lowerer;
use crate::compute::{Scalar, TensorExpr, TensorParamId};
use crate::expr::ExprId;
use crate::stmt::ValueExpr;
use ptxc_core::DType;
use ptxc_core::float::Overflow;

impl Lowerer<'_, '_> {
    /// `expr` as a kernel value. `reduced` stands in for the definition's
    /// one reduction node where `expr` holds it; a reduction's body and an
    /// elementwise output hold none (D40), so there it is never read.
    pub(super) fn value(&mut self, expr: &TensorExpr, reduced: &ValueExpr) -> ValueExpr {
        if let Some(tensor) = self.widened_as(expr)
            && let Some(tile) = self.tile_load(tensor)
        {
            return tile;
        }
        if let TensorExpr::Load { tensor, index, padding } = expr {
            return self.load(*tensor, index, *padding);
        }
        if let TensorExpr::Cast { to, overflow, value } = expr
            && self.is_unchanged_by(value, (*to, *overflow))
        {
            return self.value(value, reduced);
        }
        self.operation(expr, &mut |this, operand| this.value(operand, reduced))
            .unwrap_or_else(|| reduced.clone())
    }

    /// Whether a cast of `value` to `to` changes nothing: one to its own type,
    /// but for an FP8 type's infinities, which saturate.
    fn is_unchanged_by(&self, value: &TensorExpr, (to, overflow): (DType, Overflow)) -> bool {
        let saturates =
            overflow == Overflow::Saturate && matches!(to, DType::F8E4M3Fn | DType::F8E5M2);
        self.compute.dtype_of(value) == to && !saturates
    }

    /// A load of `tensor` at compute-level `index`: from its tile, if it is
    /// staged, or else from the input, or `padding` outside it.
    fn load(
        &mut self,
        tensor: TensorParamId,
        index: &[ExprId],
        padding: Option<Scalar>,
    ) -> ValueExpr {
        if let Some(tile) = self.tile_load(tensor) {
            return tile;
        }
        if let Some(padding) = padding {
            return self.padded_load(tensor, index, padding);
        }
        let position = self.input_position(tensor, index);
        self.input_element(tensor, position)
    }

    /// `expr`'s own operation, on what `operand` makes of its operands;
    /// `None` for a load or a reduction, which are none.
    pub(super) fn operation(
        &mut self,
        expr: &TensorExpr,
        operand: &mut dyn FnMut(&mut Self, &TensorExpr) -> ValueExpr,
    ) -> Option<ValueExpr> {
        let mut sub = |this: &mut Self, value: &TensorExpr| Box::new(operand(this, value));
        Some(match expr {
            TensorExpr::Const(scalar) => ValueExpr::Const(scalar.held()),
            TensorExpr::Index { index, dtype } => {
                ValueExpr::Index { index: self.translate(*index), dtype: *dtype }
            }
            TensorExpr::Unary(op, operand) => ValueExpr::Unary(*op, sub(self, operand)),
            TensorExpr::Binary(op, lhs, rhs) => {
                ValueExpr::Binary(*op, sub(self, lhs), sub(self, rhs))
            }
            TensorExpr::Cast { to, overflow, value } => {
                ValueExpr::Cast { to: *to, overflow: *overflow, value: sub(self, value) }
            }
            TensorExpr::Select { condition, then, otherwise } => ValueExpr::Select {
                condition: sub(self, condition),
                then: sub(self, then),
                otherwise: sub(self, otherwise),
            },
            TensorExpr::Load { .. }
            | TensorExpr::Reduce { .. }
            | TensorExpr::ArgReduce { .. }
            | TensorExpr::SoftmaxSum { .. } => return None,
        })
    }
}
