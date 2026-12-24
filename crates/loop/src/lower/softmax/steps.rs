//! The statements of a softmax sum's pass: the sums' starting values, each
//! tile of keys' products, row and element updates, and the output.

use super::{Roles, RowState, Weighted};
use crate::compute::{BinaryOp, InfSign, ReduceOp, Scalar, TensorExpr, UnaryOp};
use crate::expr::ExprId;
use crate::lower::combine::{combine, identity};
use crate::lower::context::Lowerer;
use crate::schedule::LoopId;
use crate::stmt::{BufferId, Condition, Stmt, ValueExpr};
use ptxc_core::DType;

pub(super) const fn load(buffer: BufferId, index: ExprId) -> ValueExpr {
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

/// The lowest f32, which a maximum starts from and a hidden key's logit is.
const fn lowest() -> ValueExpr {
    ValueExpr::Const(identity(ReduceOp::Max, DType::F32))
}

/// `value`, or negative infinity where `visible` fails: a key the row does
/// not see.
pub(super) fn hidden_past(visible: Condition, value: ValueExpr) -> ValueExpr {
    let index = |index| Box::new(ValueExpr::Index { index, dtype: DType::I64 });
    let seen = ValueExpr::Binary(BinaryOp::Less, index(visible.index), index(visible.bound));
    ValueExpr::Select {
        condition: Box::new(seen),
        then: Box::new(value),
        otherwise: Box::new(lowest()),
    }
}

/// `buffer[index]` raised to the larger of itself and `value`.
pub(super) fn raise(buffer: BufferId, index: ExprId, value: ValueExpr) -> Stmt {
    Stmt::Store { buffer, index, value: binary(BinaryOp::Max, load(buffer, index), value) }
}

/// `buffer[index] += weight * value`.
pub(super) fn accumulate(
    (buffer, index): (BufferId, ExprId),
    weight: ValueExpr,
    value: ValueExpr,
) -> Stmt {
    let addend = Box::new(load(buffer, index));
    let sum = ValueExpr::MulAdd { lhs: Box::new(weight), rhs: Box::new(value), addend };
    Stmt::Store { buffer, index, value: sum }
}

/// What the current row's exponentials subtract, set from its new maximum:
/// that, or 0 while it is negative infinity, so a hidden key before the
/// first visible one adds `exp(-inf) = 0` rather than `exp(-inf - -inf)`,
/// which is NaN.
pub(super) fn set_shift(rows: &RowState) -> Stmt {
    let peak = load(rows.peak, rows.index);
    let unbounded = ValueExpr::Unary(UnaryOp::IsInf(InfSign::Negative), Box::new(peak.clone()));
    let value = ValueExpr::Select {
        condition: Box::new(unbounded),
        then: Box::new(zero()),
        otherwise: Box::new(peak),
    };
    Stmt::Store { buffer: rows.shift, index: rows.index, value }
}

/// The weight of keys of logit `logit` in the current row, before the sum
/// of exponentials divides it.
pub(super) fn weight(rows: &RowState, logit: ValueExpr) -> ValueExpr {
    exp(binary(BinaryOp::Sub, logit, load(rows.shift, rows.index)))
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
        let row_starts = Stmt::Seq(vec![
            Stmt::Store { buffer: rows.max, index: rows.index, value: lowest() },
            Stmt::Store { buffer: rows.total, index: rows.index, value: zero() },
        ]);
        let element_start =
            Stmt::Store { buffer: weighted.sum, index: weighted.index, value: zero() };
        Stmt::Seq(vec![
            self.wrap_serial(&roles.rows, row_starts),
            self.wrap_serial(&roles.elements, element_start),
        ])
    }

    /// Each row's product for each key of the tile, reduced over the
    /// product's loops, if the logit holds one.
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
        let index = rows.key_index;
        let start = Stmt::Store { buffer, index, value: ValueExpr::Const(identity(*op, dtype)) };
        let start = self.wrap_serial(&[&roles.tile[..], &roles.rows].concat(), start);
        let unused = ValueExpr::Const(Scalar::bool(false));
        let term = self.value(body, &unused);
        let value = combine(*op, dtype, load(buffer, index), term);
        let update = Stmt::Store { buffer, index, value };
        let update = self.wrap_key_guards(roles, &roles.product, &update);
        Stmt::Seq(vec![start, update])
    }

    /// Each row's logits for the tile's keys, and its maximum and sum
    /// updated by them: the sum so far rescaled once for them all.
    pub(super) fn row_update(
        &mut self,
        logit: &TensorExpr,
        roles: &Roles,
        rows: &RowState,
    ) -> Stmt {
        let index = rows.index;
        let store = |buffer, value| Stmt::Store { buffer, index, value };
        let keep = store(rows.peak, load(rows.max, index));
        let score = self.score(logit, roles, rows);
        let rescale = weight(rows, load(rows.max, index));
        let rescaled = binary(BinaryOp::Mul, load(rows.total, index), load(rows.rescale, index));
        let settle = Stmt::Seq(vec![
            set_shift(rows),
            store(rows.rescale, rescale),
            store(rows.total, rescaled),
            store(rows.max, load(rows.peak, index)),
        ]);
        let tile_and_rows = [&roles.tile[..], &roles.rows].concat();
        Stmt::Seq(vec![
            self.wrap_serial(&roles.rows, keep),
            score,
            self.wrap_serial(&roles.rows, settle),
            self.wrap_serial(&tile_and_rows, weigh(rows)),
        ])
    }

    /// Each row's logit for each key of the tile, negative infinity for one
    /// the row does not see or past the axis's end, raising its maximum.
    fn score(&mut self, logit: &TensorExpr, roles: &Roles, rows: &RowState) -> Stmt {
        let product = rows
            .product
            .map_or(ValueExpr::Const(Scalar::bool(false)), |buffer| load(buffer, rows.key_index));
        let value = self.value(logit, &product);
        let store = |value| Stmt::Store { buffer: rows.logit, index: rows.key_index, value };
        let scored = match roles.visible {
            Some(visible) => store(hidden_past(visible, value)),
            None => store(value),
        };
        let peak = raise(rows.peak, rows.index, load(rows.logit, rows.key_index));
        let tile_and_rows = [&roles.tile[..], &roles.rows].concat();
        let start = if self.overhangs(roles, &roles.rows) {
            self.wrap_serial(&tile_and_rows, store(lowest()))
        } else {
            Stmt::Seq(Vec::new())
        };
        let scored = self.wrap_key_guards(roles, &roles.rows, &scored);
        let peak = self.wrap_serial(&tile_and_rows, peak);
        Stmt::Seq(vec![start, scored, peak])
    }

    /// Each element's weighted sum, rescaled once, plus each of the tile's
    /// keys' weight times its value.
    pub(super) fn element_update(
        &mut self,
        value: &TensorExpr,
        roles: &Roles,
        rows: &RowState,
        weighted: &Weighted,
    ) -> Stmt {
        let unused = ValueExpr::Const(Scalar::bool(false));
        let contribution = self.value(value, &unused);
        let (sum, index) = (weighted.sum, weighted.index);
        let rescaled = binary(BinaryOp::Mul, load(sum, index), load(rows.rescale, rows.index));
        let rescale = Stmt::Store { buffer: sum, index, value: rescaled };
        let add = accumulate((sum, index), load(rows.weight, rows.key_index), contribution);
        Stmt::Seq(vec![
            self.wrap_serial(&roles.elements, rescale),
            self.wrap_key_guards(roles, &roles.elements, &add),
        ])
    }

    /// Whether some of the tile's points around `loops` lie past the end of
    /// an axis, so `wrap_key_guards` skips them.
    fn overhangs(&self, roles: &Roles, loops: &[LoopId]) -> bool {
        !self.guards_within(roles, loops).is_empty() || self.key_unchecked(roles, loops)
    }

    /// `body` inside the tile's loops and `loops`, run only at points of
    /// the axes, where a split overhangs.
    fn wrap_key_guards(&mut self, roles: &Roles, loops: &[LoopId], body: &Stmt) -> Stmt {
        let guards = self.guards_within(roles, loops);
        let body = if self.key_unchecked(roles, loops) {
            let then = Box::new(body.clone());
            Stmt::If { condition: roles.exists, then, otherwise: None }
        } else {
            body.clone()
        };
        let nest = self.serial_among(&[&roles.tile[..], loops].concat());
        self.wrap_guarded_loops(&nest, &guards, &body)
    }

    /// The output from each element's weighted sum over its row's sum: 0
    /// over no keys, as a sum of nothing is.
    pub(super) fn write_sum_back(
        &mut self,
        roles: &Roles,
        rows: &RowState,
        weighted: &Weighted,
    ) -> Stmt {
        let mut keys = roles.keys.iter().chain(&roles.tile);
        let no_keys = keys.any(|&id| self.tree.loops()[id].extent.get() == 0);
        let result = if no_keys {
            zero()
        } else {
            binary(BinaryOp::Div, load(weighted.sum, weighted.index), load(rows.total, rows.index))
        };
        let store = self.store_output(&result);
        self.wrap_serial(&roles.elements, store)
    }
}

/// The current key's weight in the current row, added to the row's sum.
fn weigh(rows: &RowState) -> Stmt {
    let (buffer, index) = (rows.total, rows.index);
    let value = weight(rows, load(rows.logit, rows.key_index));
    let sum = binary(BinaryOp::Add, load(buffer, index), load(rows.weight, rows.key_index));
    Stmt::Seq(vec![
        Stmt::Store { buffer: rows.weight, index: rows.key_index, value },
        Stmt::Store { buffer, index, value: sum },
    ])
}
