//! Lowered values and indices with loop variables replaced at once.

use super::context::Lowerer;
use crate::expr::{ExprId, VarId};
use crate::stmt::{FragmentTile, ValueExpr};
use std::collections::HashMap;

impl Lowerer<'_, '_> {
    /// `index` with every read of a variable `values` maps replaced by its
    /// value, simplified.
    pub(super) fn substituted_index(
        &mut self,
        index: ExprId,
        values: &HashMap<VarId, ExprId>,
    ) -> ExprId {
        let substituted = self.kernel.exprs.substitute_all(index, values);
        self.simplify(substituted)
    }

    /// `value` with every read of a variable `values` maps replaced by its
    /// value in every index it reads.
    pub(super) fn substituted(
        &mut self,
        value: &ValueExpr,
        values: &HashMap<VarId, ExprId>,
    ) -> ValueExpr {
        let sub =
            |this: &mut Self, operand: &ValueExpr| Box::new(this.substituted(operand, values));
        match value {
            ValueExpr::Load { buffer, index } => {
                ValueExpr::Load { buffer: *buffer, index: self.substituted_index(*index, values) }
            }
            ValueExpr::Int4 { pair, half } => ValueExpr::Int4 {
                pair: sub(self, pair),
                half: self.substituted_index(*half, values),
            },
            ValueExpr::Index { index, dtype } => {
                ValueExpr::Index { index: self.substituted_index(*index, values), dtype: *dtype }
            }
            ValueExpr::Aligned(tile) => ValueExpr::Aligned(FragmentTile {
                tile: self.substituted_index(tile.tile, values),
                ..*tile
            }),
            ValueExpr::Const(_) | ValueExpr::Element(_) => value.clone(),
            ValueExpr::Unary(op, operand) => ValueExpr::Unary(*op, sub(self, operand)),
            ValueExpr::Binary(op, lhs, rhs) => {
                ValueExpr::Binary(*op, sub(self, lhs), sub(self, rhs))
            }
            ValueExpr::Cast { to, overflow, value } => {
                ValueExpr::Cast { to: *to, overflow: *overflow, value: sub(self, value) }
            }
            ValueExpr::Select { condition, then, otherwise } => ValueExpr::Select {
                condition: sub(self, condition),
                then: sub(self, then),
                otherwise: sub(self, otherwise),
            },
            ValueExpr::MulAdd { lhs, rhs, addend } => ValueExpr::MulAdd {
                lhs: sub(self, lhs),
                rhs: sub(self, rhs),
                addend: sub(self, addend),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::super::context::Lowerer;
    use super::super::parts::KernelParts;
    use crate::compute::{BinaryOp, ComputeBuilder, ComputeName, TensorExpr, TensorName, VarName};
    use crate::expr::VarId;
    use crate::schedule::Schedule;
    use crate::stmt::{BufferId, FragmentTile, KernelVar, ValueExpr};
    use ptxc_core::{DType, Dim, Idx, Shape};
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn every_index_a_value_reads_takes_each_variable_s_value_at_once() {
        let mut compute = ComputeBuilder::new(ComputeName::new("copy"));
        let x =
            compute.input(TensorName::new("x"), DType::F32, Shape::new(vec![Dim::new(8)]).unwrap());
        let (_, i) = compute.spatial(VarName::new("i"), Dim::new(8));
        compute.output(TensorName::new("y"), TensorExpr::load(x, vec![i]));
        let compute = Arc::new(compute.finish().unwrap());
        let schedule = Schedule::new(Arc::clone(&compute));
        let mut parts = KernelParts::of(schedule.loops());
        let j = parts.vars.push(KernelVar::Loop(VarName::new("j")));
        let mut lowerer = Lowerer::new(&mut parts, &compute, schedule.loops());
        let [i, j] = [VarId::new(0), j].map(|var| lowerer.kernel.exprs.var(var));
        let buffer = BufferId::new(0);
        let tile = FragmentTile { buffer, tile: i };
        let value = ValueExpr::Binary(
            BinaryOp::Add,
            Box::new(ValueExpr::Load { buffer, index: j }),
            Box::new(ValueExpr::Binary(
                BinaryOp::Add,
                Box::new(ValueExpr::Aligned(tile)),
                Box::new(ValueExpr::Index { index: i, dtype: DType::I64 }),
            )),
        );
        // `i` becomes `j` and `j` becomes 3, neither substituted into the
        // other's value.
        let three = lowerer.constant(3);
        let values = HashMap::from([(VarId::new(0), j), (VarId::new(1), three)]);

        let substituted = lowerer.substituted(&value, &values);

        let expected = ValueExpr::Binary(
            BinaryOp::Add,
            Box::new(ValueExpr::Load { buffer, index: three }),
            Box::new(ValueExpr::Binary(
                BinaryOp::Add,
                Box::new(ValueExpr::Aligned(FragmentTile { buffer, tile: j })),
                Box::new(ValueExpr::Index { index: j, dtype: DType::I64 }),
            )),
        );
        assert_eq!(substituted, expected);
    }
}
