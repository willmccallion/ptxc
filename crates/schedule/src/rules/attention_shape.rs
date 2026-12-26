//! Recognises attention in a softmax sum: a logit summing the product of a
//! query and a key over one axis, weighing a value.

use ptxc_loop::{
    BinaryOp, ComputeDef, Expr, ExprId, IndexVar, IterVarId, ReduceOp, TensorExpr, TensorParamId,
};

/// Attention's operands, and the axes it sums over.
pub(crate) struct AttentionShape {
    pub(crate) queries: OperandRead,
    pub(crate) keys: OperandRead,
    pub(crate) values: OperandRead,
    /// The softmax's axis.
    pub(crate) key: IterVarId,
    /// The axis of a query and a key's product.
    pub(crate) depth: IterVarId,
}

/// An operand, its load's index, and every axis that reads.
pub(crate) struct OperandRead {
    pub(crate) tensor: TensorParamId,
    pub(crate) axes: Vec<IterVarId>,
    index: Vec<ExprId>,
}

impl OperandRead {
    /// Whether adjacent points of `axis` read adjacent elements along each
    /// dimension of the operand that they move along.
    pub(crate) fn is_adjacent_along(&self, compute: &ComputeDef, axis: IterVarId) -> bool {
        self.index.iter().all(|&part| is_offset_by(compute, part, axis))
    }
}

/// `compute` as attention: a softmax sum whose logit sums the product of a
/// load of Q and a load of K over one axis, and whose value is a load of V.
/// K is the one that reads the softmax's axis.
pub(crate) fn attention_shape(compute: &ComputeDef) -> Option<AttentionShape> {
    let reduction = compute.outputs().first()?.expr.reduction()?;
    let TensorExpr::SoftmaxSum { axis: key, logit, value, .. } = reduction else { return None };
    let TensorExpr::Reduce { op: ReduceOp::Sum, axes, body } = logit.reduction()? else {
        return None;
    };
    let [depth] = axes[..] else { return None };
    let TensorExpr::Binary(BinaryOp::Mul, first, second) = body.as_ref() else { return None };
    let read = |operand: &TensorExpr| operand_read(compute, operand);
    let (first, second, values) = (read(first)?, read(second)?, read(value)?);
    let (queries, keys) = if second.axes.contains(key) { (first, second) } else { (second, first) };
    Some(AttentionShape { queries, keys, values, key: *key, depth })
}

/// What `expr` reads, if it is a load, widened by a cast if at all.
fn operand_read(compute: &ComputeDef, expr: &TensorExpr) -> Option<OperandRead> {
    let read = match expr {
        TensorExpr::Cast { value, .. } => value.as_ref(),
        other => other,
    };
    let TensorExpr::Load { tensor, index, padding: None } = read else { return None };
    Some(OperandRead { tensor: *tensor, axes: axes_of(compute, index), index: index.clone() })
}

/// Whether `expr` reads `axis` only as itself, added to what else it reads.
fn is_offset_by(compute: &ComputeDef, expr: ExprId, axis: IterVarId) -> bool {
    match compute.exprs().get(expr) {
        Expr::Var(_) => true,
        Expr::Add(a, b) => is_offset_by(compute, a, axis) && is_offset_by(compute, b, axis),
        _ => !axes_of(compute, &[expr]).contains(&axis),
    }
}

/// Every axis `index` reads, in any of its expressions.
fn axes_of(compute: &ComputeDef, index: &[ExprId]) -> Vec<IterVarId> {
    index
        .iter()
        .flat_map(|&expr| compute.exprs().vars(expr))
        .filter_map(|var| match compute.vars()[var] {
            IndexVar::Iter(axis) => Some(axis),
            IndexVar::Loaded { .. } => None,
        })
        .collect()
}
