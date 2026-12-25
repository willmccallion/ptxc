//! What index expressions are known to be: how many factors of two every
//! value has, and how they step with a loop variable. Vector and matrix
//! accesses need their addresses aligned and their elements adjacent.

use ptxc_loop::{Expr, ExprArena, ExprId, VarId};

/// The most factors of two `twos` counts, past any an index can hold.
const MAX_TWOS: u32 = 63;

/// The most factors of two every value of index `id` is sure to have, with
/// `zero`, if given, at 0.
pub(super) fn twos(exprs: &ExprArena, id: ExprId, zero: Option<VarId>) -> u32 {
    match exprs.get(id) {
        Expr::Const(value) => value.trailing_zeros().min(MAX_TWOS),
        Expr::Var(var) if Some(var) == zero => MAX_TWOS,
        Expr::Var(_) => 0,
        Expr::FloorDiv(a, b) => match exprs.get(b) {
            Expr::Const(divisor) if u64::try_from(divisor).is_ok_and(u64::is_power_of_two) => {
                twos(exprs, a, zero).saturating_sub(divisor.trailing_zeros())
            }
            _ => 0,
        },
        // `floormod(a, b) = a - b * floordiv(a, b)`.
        Expr::Add(a, b) | Expr::Min(a, b) | Expr::Max(a, b) | Expr::FloorMod(a, b) => {
            twos(exprs, a, zero).min(twos(exprs, b, zero))
        }
        Expr::Mul(a, b) => (twos(exprs, a, zero) + twos(exprs, b, zero)).min(MAX_TWOS),
    }
}

/// How much index `id` grows for each step of `var`, if `var` is a term of
/// a sum of terms: `None` where it is under a product, as an index scaling
/// it has, or a division or a minimum.
pub(super) fn step(exprs: &ExprArena, id: ExprId, var: VarId) -> Option<i64> {
    if !exprs.vars(id).contains(&var) {
        return Some(0);
    }
    match exprs.get(id) {
        Expr::Var(_) => Some(1),
        Expr::Add(a, b) => step(exprs, a, var)?.checked_add(step(exprs, b, var)?),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::twos;
    use ptxc_core::Idx;
    use ptxc_loop::{ExprArena, VarId};

    #[test]
    fn a_quotient_by_a_power_of_two_has_that_many_fewer_twos_and_any_other_none() {
        let mut exprs = ExprArena::new();
        let var = exprs.var(VarId::new(0));
        let eight = exprs.constant(8);
        let eighths = exprs.mul(var, eight);
        let mut quotient = |divisor| {
            let divisor = exprs.constant(divisor);
            let quotient = exprs.floor_div(eighths, divisor);
            twos(&exprs, quotient, None)
        };

        assert_eq!([1, 2, 8, 16].map(&mut quotient), [3, 2, 0, 0]);
        assert_eq!([3, 6, -2].map(quotient), [0, 0, 0]);
    }
}
