//! What a staged tile or registers may hold in place of an input's elements:
//! the float each is read as (D172, D177, D179), as Halide's `compute_at`
//! stores a stage's values where a loop needs them.

use super::{ComputeDef, IndexVar, IterVarId, TensorExpr, TensorParamId};
use crate::compute::BinaryOp;
use crate::expr::{Expr, ExprId, VarId};
use ptxc_core::DType;

impl ComputeDef {
    /// The float every load of `tensor`, of 4- or 8-bit integers, is read
    /// as: the largest expression around the load that has one value for
    /// each element, such as a weight times its block's scale, without the
    /// casts that only widen it. `None` if `tensor` is of another type, is
    /// not read, or is read as an integer or in more than one way.
    pub fn widened_read(&self, tensor: TensorParamId) -> Option<&TensorExpr> {
        let input = self.inputs().get(tensor)?;
        if !matches!(input.dtype, DType::I4 | DType::I8 | DType::U8) {
            return None;
        }
        self.agreed_float(self.reads_of(tensor).map(|read| self.unwidened(read)))
    }

    /// The float registers hold for each element of `tensor`: its
    /// `widened_read` with the casts that widen it, where every load has
    /// them, and likewise of 16-bit floats. A register is 32 bits wide, so
    /// narrower elements would be packed into it and unpacked at each use.
    pub(crate) fn register_read(&self, tensor: TensorParamId) -> Option<&TensorExpr> {
        let stored = self.inputs().get(tensor)?.dtype;
        let is_narrow =
            matches!(stored, DType::I4 | DType::I8 | DType::U8 | DType::F16 | DType::Bf16);
        let whole = is_narrow.then(|| self.agreed_float(self.reads_of(tensor)))?;
        whole.or_else(|| self.widened_read(tensor))
    }

    /// The float all of `reads` are, if they are one.
    fn agreed_float<'e>(
        &self,
        mut reads: impl Iterator<Item = &'e TensorExpr>,
    ) -> Option<&'e TensorExpr> {
        let first = reads.next()?;
        let is_float = matches!(self.dtype_of(first), DType::F16 | DType::Bf16 | DType::F32);
        (is_float && reads.all(|read| read == first)).then_some(first)
    }

    /// What each load of `tensor` is read as.
    fn reads_of(&self, tensor: TensorParamId) -> impl Iterator<Item = &TensorExpr> {
        let mut reads = Vec::new();
        for output in self.outputs() {
            self.collect_reads(&output.expr, tensor, &mut reads);
        }
        reads.into_iter()
    }

    /// The type of `tensor`'s `widened_read`.
    pub fn widened_dtype(&self, tensor: TensorParamId) -> Option<DType> {
        self.widened_read(tensor).map(|read| self.dtype_of(read))
    }

    /// Adds to `reads` what each load of `tensor` in `expr` is read as.
    fn collect_reads<'e>(
        &self,
        expr: &'e TensorExpr,
        tensor: TensorParamId,
        reads: &mut Vec<&'e TensorExpr>,
    ) {
        if self.is_value_of_element(expr, tensor) {
            reads.push(expr);
            return;
        }
        for operand in expr.operands() {
            self.collect_reads(operand, tensor, reads);
        }
    }

    /// Whether `expr` has one value for each element of `tensor`: it loads
    /// the tensor once, and all else it loads is placed by axes that alone
    /// index the tensor. It must be 0 where its loads are, as a tile holds
    /// zeros where it overhangs its input.
    fn is_value_of_element(&self, expr: &TensorExpr, tensor: TensorParamId) -> bool {
        let is_own = |load: &&TensorExpr| matches!(load, TensorExpr::Load { tensor: read, .. } if *read == tensor);
        let (own, beside): (Vec<_>, Vec<_>) = expr.loads().into_iter().partition(is_own);
        let [TensorExpr::Load { index, padding, .. }] = own[..] else { return false };
        let axes: Vec<IterVarId> = index.iter().filter_map(|&part| self.lone_axis(part)).collect();
        let is_placed = |load: &TensorExpr| {
            let reads = load.indices().into_iter().flat_map(|part| self.exprs().vars(part));
            reads.into_iter().all(|var| self.axis_of(var).is_some_and(|axis| axes.contains(&axis)))
        };
        let is_padded =
            |load: &TensorExpr| matches!(load, TensorExpr::Load { padding: Some(_), .. });
        let all_placed = beside.iter().all(|load| is_placed(load) && !is_padded(load));
        vanishes(expr) && all_placed && (beside.is_empty() || padding.is_none())
    }

    /// The axis `part` of an index is, if it is one alone.
    pub(crate) fn lone_axis(&self, part: ExprId) -> Option<IterVarId> {
        let Expr::Var(var) = self.exprs().get(part) else { return None };
        self.axis_of(var)
    }

    /// The axis `var` stands for, if it does for one.
    fn axis_of(&self, var: VarId) -> Option<IterVarId> {
        match self.vars()[var] {
            IndexVar::Iter(axis) => Some(axis),
            IndexVar::Loaded { .. } => None,
        }
    }

    /// `expr` without the casts around it from one float to a wider one.
    fn unwidened<'e>(&self, expr: &'e TensorExpr) -> &'e TensorExpr {
        let TensorExpr::Cast { to: DType::F32, value, .. } = expr else { return expr };
        if matches!(self.dtype_of(value), DType::F16 | DType::Bf16) { value } else { expr }
    }
}

/// Whether `expr` is 0 where everything it loads is.
fn vanishes(expr: &TensorExpr) -> bool {
    match expr {
        TensorExpr::Load { .. } => true,
        TensorExpr::Const(scalar) => scalar.is_zero(),
        TensorExpr::Cast { value, .. } => vanishes(value),
        TensorExpr::Binary(BinaryOp::Mul, a, b) => vanishes(a) || vanishes(b),
        TensorExpr::Binary(BinaryOp::Add | BinaryOp::Sub, a, b) => vanishes(a) && vanishes(b),
        _ => false,
    }
}
