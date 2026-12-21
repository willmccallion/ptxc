//! The statements of a softmax sum's pass: the sums' starting values, each
//! key's product, row and element updates, and the output.

use super::{Roles, RowState, Weighted};
use crate::compute::{BinaryOp, InfSign, ReduceOp, Scalar, TensorExpr, UnaryOp};
use crate::expr::ExprId;
use crate::lower::combine::{combine, identity};
use crate::lower::context::Lowerer;
use crate::stmt::{BufferId, Stmt, ValueExpr};
use ptxc_core::DType;

const fn load(buffer: BufferId, index: ExprId) -> ValueExpr {
    ValueExpr::Load { buffer, index }
}

fn binary(op: BinaryOp, lhs: ValueExpr, rhs: ValueExpr) -> ValueExpr {
    ValueExpr::Binary(op, Box::new(lhs), Box::new(rhs))
}

fn exp(value: ValueExpr) -> ValueExpr {
    ValueExpr::Unary(UnaryOp::Exp, Box::new(value))
}

const fn zero() -> ValueExpr {
    ValueExpr::Const(Scalar::zero(DType::F32))
}

impl Lowerer<'_, '_> {
    /// Each row's maximum at the lowest f32, as a maximum starts, and its
    /// sum and each element's weighted sum at 0.
    pub(super) fn initialise_sums(
        &mut self,
        roles: &Roles,
        rows: &RowState,
        weighted: &Weighted,
    ) -> Stmt {
        let lowest = ValueExpr::Const(identity(ReduceOp::Max, DType::F32));
        let row_starts = Stmt::Seq(vec![
            Stmt::Store { buffer: rows.max, index: rows.index, value: lowest },
            Stmt::Store { buffer: rows.total, index: rows.index, value: zero() },
        ]);
        let element_start =
            Stmt::Store { buffer: weighted.sum, index: weighted.index, value: zero() };
        Stmt::Seq(vec![
            self.wrap_loops(&roles.rows, row_starts),
            self.wrap_loops(&roles.elements, element_start),
        ])
    }

    /// The current key's product for each row, reduced over the product's
    /// loops, if the logit holds one.
    pub(super) fn product_nest(
        &mut self,
        logit: &TensorExpr,
        roles: &Roles,
        rows: &RowState,
    ) -> Stmt {
        let (Some(TensorExpr::Reduce { op, body, .. }), Some(buffer)) =
            (logit.reduction(), rows.product)
        else {
            return Stmt::Seq(Vec::new());
        };
        let dtype = self.compute.dtype_of(body);
        let start = Stmt::Store {
            buffer,
            index: rows.index,
            value: ValueExpr::Const(identity(*op, dtype)),
        };
        let start = self.wrap_loops(&roles.rows, start);
        let unused = ValueExpr::Const(Scalar::bool(false));
        let term = self.value(body, &unused);
        let update = Stmt::Store {
            buffer,
            index: rows.index,
            value: combine(*op, dtype, load(buffer, rows.index), term),
        };
        let guards = self.guards_within(roles, &roles.product);
        let update = self.wrap_guarded_loops(&roles.product, &guards, &update);
        Stmt::Seq(vec![start, update])
    }

    /// Each row's logit for the current key, and its maximum and sum
    /// updated by it. The exponentials subtract 0 while the maximum is
    /// negative infinity, so a hidden key before the first visible one
    /// adds `exp(-inf) = 0` rather than `exp(-inf - -inf)`, which is NaN.
    pub(super) fn row_update(
        &mut self,
        logit: &TensorExpr,
        roles: &Roles,
        rows: &RowState,
    ) -> Stmt {
        let index = rows.index;
        let product = rows
            .product
            .map_or(ValueExpr::Const(Scalar::bool(false)), |buffer| load(buffer, index));
        let logit_value = self.value(logit, &product);
        let current = load(rows.logit, index);
        let max = load(rows.max, index);
        let shift = load(rows.shift, index);
        let new_max = binary(BinaryOp::Max, max.clone(), current.clone());
        let unbounded =
            ValueExpr::Unary(UnaryOp::IsInf(InfSign::Negative), Box::new(new_max.clone()));
        let safe = ValueExpr::Select {
            condition: Box::new(unbounded),
            then: Box::new(zero()),
            otherwise: Box::new(new_max.clone()),
        };
        let store = |buffer, value| Stmt::Store { buffer, index, value };
        let total = ValueExpr::MulAdd {
            lhs: Box::new(load(rows.total, index)),
            rhs: Box::new(load(rows.rescale, index)),
            addend: Box::new(load(rows.weight, index)),
        };
        let update = Stmt::Seq(vec![
            store(rows.logit, logit_value),
            store(rows.shift, safe),
            store(rows.rescale, exp(binary(BinaryOp::Sub, max, shift.clone()))),
            store(rows.weight, exp(binary(BinaryOp::Sub, current, shift))),
            store(rows.total, total),
            store(rows.max, new_max),
        ]);
        let update = Self::when_visible(roles, update);
        let guards = self.guards_within(roles, &roles.rows);
        let nest = self.wrap_guarded_loops(&roles.rows, &guards, &update);
        self.when_key_exists(roles, &roles.rows, nest)
    }

    /// Each element's weighted sum, rescaled, plus the current key's
    /// weight times its value.
    pub(super) fn element_update(
        &mut self,
        value: &TensorExpr,
        roles: &Roles,
        rows: &RowState,
        weighted: &Weighted,
    ) -> Stmt {
        let unused = ValueExpr::Const(Scalar::bool(false));
        let contribution = self.value(value, &unused);
        let rescaled = binary(
            BinaryOp::Mul,
            load(weighted.sum, weighted.index),
            load(rows.rescale, rows.index),
        );
        let update = Stmt::Store {
            buffer: weighted.sum,
            index: weighted.index,
            value: ValueExpr::MulAdd {
                lhs: Box::new(load(rows.weight, rows.index)),
                rhs: Box::new(contribution),
                addend: Box::new(rescaled),
            },
        };
        let update = Self::when_visible(roles, update);
        let guards = self.guards_within(roles, &roles.elements);
        let nest = self.wrap_guarded_loops(&roles.elements, &guards, &update);
        self.when_key_exists(roles, &roles.elements, nest)
    }

    /// The output from each element's weighted sum over its row's sum: 0
    /// over no keys, as a sum of nothing is.
    pub(super) fn write_sum_back(
        &mut self,
        roles: &Roles,
        rows: &RowState,
        weighted: &Weighted,
    ) -> Stmt {
        let no_keys = roles.keys.iter().any(|&id| self.tree.loops()[id].extent.get() == 0);
        let result = if no_keys {
            zero()
        } else {
            binary(BinaryOp::Div, load(weighted.sum, weighted.index), load(rows.total, rows.index))
        };
        let store = self.store_output(&result);
        self.wrap_loops(&roles.elements, store)
    }
}
