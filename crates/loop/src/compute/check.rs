//! Type-checks a compute definition's outputs: element types, loads, index
//! variables, the scope of the one reduction axis set (and of the product in
//! a softmax sum's logit), and that every load stays within its tensor over
//! the iteration domain.

use super::compute_def::{IndexVar, TensorParam};
use super::destination::Destination;
use super::error::ComputeError;
use super::iter_var::{IterKind, IterVar, IterVarId};
use super::names::TensorName;
use super::scalar::Scalar;
use super::tensor_expr::{TensorExpr, TensorParamId};
use super::types;
use crate::expr::{ExprArena, ExprId, Interval, VarId, VarRanges};
use ptxc_core::{Axis, DType, Dim, IndexVec, Rank, Shape};
use std::collections::HashSet;
use std::mem;

/// Where a reduction being checked sits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Nesting {
    /// Outside every other reduction: the definition's one (D40).
    Outermost,
    /// In a softmax sum's logit, which may hold one product (D111).
    InLogit,
}

/// Checks outputs one by one, remembering which reduction axes are taken.
pub(super) struct Checker<'a> {
    exprs: &'a ExprArena,
    vars: &'a IndexVec<VarId, IndexVar>,
    iter_vars: &'a IndexVec<IterVarId, IterVar>,
    inputs: &'a IndexVec<TensorParamId, TensorParam>,
    reduced: HashSet<IterVarId>,
    /// The definition's reduction and its element type, once checked: an
    /// output may read it again, as the same expression.
    reduction: Option<(TensorExpr, DType)>,
    /// Where a reduction met next would sit.
    nesting: Nesting,
    ranges: VarRanges,
}

impl<'a> Checker<'a> {
    pub(super) fn new(
        exprs: &'a ExprArena,
        vars: &'a IndexVec<VarId, IndexVar>,
        iter_vars: &'a IndexVec<IterVarId, IterVar>,
        inputs: &'a IndexVec<TensorParamId, TensorParam>,
    ) -> Self {
        let mut ranges = VarRanges::new();
        for (var, definition) in vars.iter_enumerated() {
            let IndexVar::Iter(axis) = definition else { continue };
            let last = iter_vars.get(*axis).and_then(|iter| iter.extent.get().checked_sub(1));
            if let Some(range) = last
                .and_then(|last| i64::try_from(last).ok())
                .and_then(|last| Interval::new(0, last))
            {
                ranges.insert(var, range);
            }
        }
        Self {
            exprs,
            vars,
            iter_vars,
            inputs,
            reduced: HashSet::new(),
            reduction: None,
            nesting: Nesting::Outermost,
            ranges,
        }
    }

    /// Whether the outputs read a reduction.
    pub(super) fn has_reduction(&self) -> bool {
        !self.reduced.is_empty()
    }

    /// The element type of an output's expression.
    pub(super) fn output(&mut self, expr: &TensorExpr) -> Result<DType, ComputeError> {
        self.dtype(expr, &[])
    }

    /// Fails unless `destination` can hold `output`, of shape `written`, at
    /// one place per element: the shapes agree but along the axis, and the
    /// start does not move along it, so no two elements share a place.
    pub(super) fn destination(
        &self,
        output: &TensorName,
        destination: &Destination,
        written: &Shape,
    ) -> Result<(), ComputeError> {
        let Destination { shape, axis, start } = destination;
        if self.has_reduction() {
            return Err(ComputeError::ReductionIntoDestination(output.clone()));
        }
        let same_rank = shape.rank() == written.rank() && shape.dim(*axis).is_some();
        let others_agree = written
            .rank()
            .axes()
            .all(|other| other == *axis || shape.dim(other) == written.dim(other));
        if !same_rank || !others_agree {
            return Err(ComputeError::DestinationShape(output.clone()));
        }
        for var in self.exprs.vars(*start) {
            self.check_var(var, &[])?;
        }
        if self.moves_along(*start, *axis) {
            return Err(ComputeError::DestinationStart(output.clone()));
        }
        Ok(())
    }

    /// Whether `index`, an expression over checked variables, reads the
    /// spatial axis at position `axis`, itself or through a loaded index.
    fn moves_along(&self, index: ExprId, axis: Axis) -> bool {
        self.exprs.vars(index).into_iter().any(|var| match self.vars.get(var) {
            Some(IndexVar::Iter(read)) => {
                let spatial = self.iter_vars.iter_enumerated();
                let mut spatial = spatial.filter(|(_, iter)| iter.kind == IterKind::Spatial);
                spatial.nth(axis.index()).is_some_and(|(id, _)| id == *read)
            }
            Some(IndexVar::Loaded { index, .. }) => {
                index.iter().any(|&inner| self.moves_along(inner, axis))
            }
            None => false,
        })
    }

    /// Fails if a reduction axis was never reduced over.
    pub(super) fn every_reduce_axis_used(&self) -> Result<(), ComputeError> {
        let unused = self
            .iter_vars
            .iter_enumerated()
            .find(|(id, var)| var.kind == IterKind::Reduce && !self.reduced.contains(id));
        match unused {
            Some((_, var)) => Err(ComputeError::UnusedReduceAxis(var.name.clone())),
            None => Ok(()),
        }
    }

    /// `expr`'s element type, where `scope` lists the reduction axes the
    /// enclosing reductions bind.
    fn dtype(&mut self, expr: &TensorExpr, scope: &[IterVarId]) -> Result<DType, ComputeError> {
        match expr {
            TensorExpr::Load { tensor, index, padding } => {
                self.load(*tensor, index, *padding, scope)
            }
            TensorExpr::Const(scalar) => Ok(scalar.dtype()),
            TensorExpr::Index { index, dtype } => {
                for var in self.exprs.vars(*index) {
                    self.check_var(var, scope)?;
                }
                types::index(*dtype)
            }
            TensorExpr::Unary(op, value) => types::unary(*op, self.dtype(value, scope)?),
            TensorExpr::Binary(op, lhs, rhs) => {
                types::binary(*op, self.dtype(lhs, scope)?, self.dtype(rhs, scope)?)
            }
            TensorExpr::Cast { to, value, .. } => self.dtype(value, scope).map(|_| *to),
            TensorExpr::Select { condition, then, otherwise } => {
                let condition = self.dtype(condition, scope)?;
                if condition != DType::Bool {
                    return Err(ComputeError::UnsupportedDType { op: "select", dtype: condition });
                }
                let (then, otherwise) = (self.dtype(then, scope)?, self.dtype(otherwise, scope)?);
                if then == otherwise {
                    Ok(then)
                } else {
                    Err(ComputeError::MixedDTypes { op: "select", lhs: then, rhs: otherwise })
                }
            }
            TensorExpr::Reduce { op, axes, body } => {
                if let Some(dtype) = self.repeated(expr) {
                    return Ok(dtype);
                }
                let nesting = mem::replace(&mut self.nesting, Nesting::Outermost);
                let inner = self.bind_axes(axes, scope, nesting)?;
                let dtype = types::reduce(*op, self.dtype(body, &inner)?)?;
                Ok(self.remember(expr, dtype))
            }
            TensorExpr::ArgReduce { kind, axis, body, .. } => {
                if let Some(dtype) = self.repeated(expr) {
                    return Ok(dtype);
                }
                let inner = self.bind_axes(&[*axis], scope, Nesting::Outermost)?;
                let dtype = self.dtype(body, &inner)?;
                if !types::arg_comparable(dtype) {
                    return Err(ComputeError::UnsupportedDType { op: kind.name(), dtype });
                }
                Ok(self.remember(expr, DType::I64))
            }
            TensorExpr::SoftmaxSum { axis, logit, value, visible } => {
                if let Some(dtype) = self.repeated(expr) {
                    return Ok(dtype);
                }
                for var in visible.map(|visible| self.exprs.vars(visible)).unwrap_or_default() {
                    self.check_var(var, scope)?;
                }
                self.softmax_sum(*axis, (logit, value), scope)?;
                Ok(self.remember(expr, DType::F32))
            }
        }
    }

    /// Checks a softmax sum over `axis`: an f32 logit, which may hold one
    /// reduction, and an f32 value, which holds none (D111).
    fn softmax_sum(
        &mut self,
        axis: IterVarId,
        (logit, value): (&TensorExpr, &TensorExpr),
        scope: &[IterVarId],
    ) -> Result<(), ComputeError> {
        let inner = self.bind_axes(&[axis], scope, Nesting::Outermost)?;
        self.nesting = Nesting::InLogit;
        let logit = self.dtype(logit, &inner);
        self.nesting = Nesting::Outermost;
        // The logit's product is its own: the value may not read it again.
        self.reduction = None;
        for dtype in [logit?, self.dtype(value, &inner)?] {
            if dtype != DType::F32 {
                return Err(ComputeError::UnsupportedDType { op: "softmax_sum", dtype });
            }
        }
        Ok(())
    }

    /// The element type of a load of `tensor` at `index`, `padding` outside
    /// it, under the reduction axes `scope`.
    fn load(
        &self,
        tensor: TensorParamId,
        index: &[ExprId],
        padding: Option<Scalar>,
        scope: &[IterVarId],
    ) -> Result<DType, ComputeError> {
        self.check_index(tensor, index, scope)?;
        let param = self.input(tensor)?;
        match padding {
            None => self.check_inside(tensor, index)?,
            Some(value) if value.dtype() != param.dtype => {
                return Err(ComputeError::PaddingType {
                    tensor: param.name.clone(),
                    expected: param.dtype,
                    actual: value.dtype(),
                });
            }
            Some(_) => {}
        }
        Ok(param.dtype)
    }

    /// The element type of `reduction` if it repeats the definition's one
    /// reduction, which an output may read more than once (D80).
    fn repeated(&self, reduction: &TensorExpr) -> Option<DType> {
        let (checked, dtype) = self.reduction.as_ref()?;
        (checked == reduction).then_some(*dtype)
    }

    /// `dtype`, after noting `reduction`, of that type, as the definition's
    /// one reduction.
    fn remember(&mut self, reduction: &TensorExpr, dtype: DType) -> DType {
        self.reduction = Some((reduction.clone(), dtype));
        dtype
    }

    /// `scope` with `axes` added, after checking this is the definition's
    /// only reduction, or the product in its logit, and each axis is a
    /// reduction axis, listed once.
    fn bind_axes(
        &mut self,
        axes: &[IterVarId],
        scope: &[IterVarId],
        nesting: Nesting,
    ) -> Result<Vec<IterVarId>, ComputeError> {
        if axes.is_empty() {
            return Err(ComputeError::EmptyReduce);
        }
        if nesting == Nesting::Outermost && self.has_reduction() {
            return Err(ComputeError::MultipleReductions);
        }
        for &axis in axes {
            let var = self.iter_vars.get(axis).ok_or(ComputeError::UnknownAxis(axis))?;
            if var.kind != IterKind::Reduce {
                return Err(ComputeError::NotAReduceAxis(var.name.clone()));
            }
            if !self.reduced.insert(axis) {
                return Err(ComputeError::ReduceAxisReused(var.name.clone()));
            }
        }
        Ok(scope.iter().chain(axes).copied().collect())
    }

    fn input(&self, tensor: TensorParamId) -> Result<&'a TensorParam, ComputeError> {
        self.inputs.get(tensor).ok_or(ComputeError::UnknownTensor(tensor))
    }

    /// Checks a load of `tensor` at `index`: one index per axis, each
    /// reading only variables that are defined and in scope.
    fn check_index(
        &self,
        tensor: TensorParamId,
        index: &[ExprId],
        scope: &[IterVarId],
    ) -> Result<(), ComputeError> {
        let param = self.input(tensor)?;
        let actual = Rank::new(index.len());
        if param.shape.rank() != actual {
            return Err(ComputeError::IndexArity {
                tensor: param.name.clone(),
                expected: param.shape.rank(),
                actual,
            });
        }
        for &expr in index {
            for var in self.exprs.vars(expr) {
                self.check_var(var, scope)?;
            }
        }
        Ok(())
    }

    /// Checks that a load of `tensor` at `index`, one index per axis,
    /// stays inside it.
    fn check_inside(&self, tensor: TensorParamId, index: &[ExprId]) -> Result<(), ComputeError> {
        let param = self.input(tensor)?;
        for (position, (&expr, &extent)) in index.iter().zip(param.shape.dims()).enumerate() {
            if !self.stays_within(expr, extent) {
                let axis = Axis::new(position);
                return Err(ComputeError::IndexOutOfBounds {
                    tensor: param.name.clone(),
                    axis,
                    extent,
                });
            }
        }
        Ok(())
    }

    /// Whether `expr` stays in `[0, extent)` over the iteration domain. An
    /// index read from a tensor is checked when it is read, not here; an
    /// empty axis makes the domain empty, so nothing is read at all.
    fn stays_within(&self, expr: ExprId, extent: Dim) -> bool {
        let read = self.exprs.vars(expr);
        let vacuous = read.iter().any(|&var| match self.vars.get(var) {
            Some(IndexVar::Loaded { .. }) => true,
            Some(IndexVar::Iter(axis)) => {
                self.iter_vars.get(*axis).is_some_and(|iter| iter.extent.get() == 0)
            }
            None => false,
        });
        if vacuous {
            return true;
        }
        let last = extent.get().checked_sub(1).and_then(|last| i64::try_from(last).ok());
        let bounds = self.exprs.bounds(expr, &self.ranges);
        bounds.zip(last).is_some_and(|(bounds, last)| bounds.min() >= 0 && bounds.max() <= last)
    }

    /// Checks that `var` may be read where `scope` is bound.
    fn check_var(&self, var: VarId, scope: &[IterVarId]) -> Result<(), ComputeError> {
        match self.vars.get(var).ok_or(ComputeError::UnknownVar(var))? {
            IndexVar::Iter(axis) => {
                let iter = self.iter_vars.get(*axis).ok_or(ComputeError::UnknownAxis(*axis))?;
                if iter.kind == IterKind::Reduce && !scope.contains(axis) {
                    return Err(ComputeError::ReduceAxisOutOfScope(iter.name.clone()));
                }
                Ok(())
            }
            IndexVar::Loaded { tensor, index, .. } => {
                let param = self.input(*tensor)?;
                if !matches!(param.dtype, DType::I32 | DType::I64) {
                    return Err(ComputeError::IndexNotInteger {
                        tensor: param.name.clone(),
                        dtype: param.dtype,
                    });
                }
                self.check_index(*tensor, index, scope)?;
                self.check_inside(*tensor, index)
            }
        }
    }
}
