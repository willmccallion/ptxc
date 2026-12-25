//! A definition's scalar expressions as kernel values, each load from where
//! the kernel holds what it reads.

use super::context::Lowerer;
use crate::compute::{Scalar, TensorExpr, TensorParamId};
use crate::expr::ExprId;
use crate::stmt::ValueExpr;
use ptxc_core::DType;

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
        if let TensorExpr::Cast { to, value, .. } = expr
            && self.is_held_as(value, *to)
        {
            return self.value(value, reduced);
        }
        self.operation(expr, &mut |this, operand| this.value(operand, reduced))
            .unwrap_or_else(|| reduced.clone())
    }

    /// Whether `read` loads an input whose staged tile holds its elements as
    /// `to`, so a cast to it changes nothing.
    fn is_held_as(&self, read: &TensorExpr, to: DType) -> bool {
        let TensorExpr::Load { tensor, .. } = read else { return false };
        self.tiles
            .iter()
            .any(|tile| tile.contents.tensor == *tensor && tile.contents.held.get() == to)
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
