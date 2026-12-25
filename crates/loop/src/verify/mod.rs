//! Verifies lowered kernels: bounds, scopes, barrier placement and the
//! fragment statements.

use crate::compute::{VarName, types};
use crate::expr::{ExprId, Interval, VarId};
use crate::schedule::ThreadAxis;
use crate::stmt::{
    Access, BufferId, KernelVar, LoweredKernel, MemScope, Stmt, ValueExpr, WARP_LANES,
};
pub use error::VerifyError;
use facts::Facts;
use ptxc_core::{DType, Dim};
use std::collections::{HashMap, HashSet};

mod async_copy;
mod error;
mod facts;
mod fragment;
mod fragment_math;
mod shuffle;

/// Checks the rules code generation relies on in `kernel`.
///
/// Every variable is bound where it is read; buffers are read and written as
/// their scope and access allow, scratch buffers only inside their
/// allocation and provably in bounds; no barrier is under a thread-dependent
/// condition; and values have the types they are used at. Global accesses
/// are in bounds by construction (D40) and not checked.
pub fn verify(kernel: &LoweredKernel) -> Result<(), VerifyError> {
    let mut scope = Scope {
        kernel,
        bound: HashSet::new(),
        loaded: HashMap::new(),
        facts: Facts::default(),
        allocated: HashSet::new(),
        agreement: Agreement::Block,
        elements: Vec::new(),
    };
    for (var, definition) in kernel.vars().iter_enumerated() {
        if let KernelVar::Thread { axis, .. } = definition {
            let _new = scope.bound.insert(var);
            if let Some(range) = kernel.launch().range(*axis) {
                scope.facts.insert_range(var, range);
            }
        }
    }
    scope.stmt(kernel.body())
}

/// How far the threads that reach a statement agree on every condition
/// around it, from most to least: every thread of the block, every lane of
/// each warp, or no more than one thread.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Agreement {
    /// A barrier may sit here.
    Block,
    /// A fragment statement may sit here.
    Warp,
    /// Neither.
    Thread,
}

/// What holds at a point of the kernel.
#[derive(Clone)]
struct Scope<'k> {
    kernel: &'k LoweredKernel,
    bound: HashSet<VarId>,
    /// How far the threads agree on each integer loaded into a variable.
    loaded: HashMap<VarId, Agreement>,
    facts: Facts,
    allocated: HashSet<BufferId>,
    /// How far the threads reaching this point agree on the conditions
    /// around it.
    agreement: Agreement,
    /// The fragments the enclosing `FragmentEach`es iterate.
    elements: Vec<BufferId>,
}

impl Scope<'_> {
    /// `body` with `var` bound to `value`, in the range of its values.
    fn binding(&self, var: VarId, value: ExprId, body: &Stmt) -> Result<(), VerifyError> {
        self.index(value)?;
        let mut inner = self.clone();
        let _new = inner.bound.insert(var);
        if let Some(range) = self.facts.bounds(self.kernel.exprs(), value) {
            inner.facts.insert_range(var, range);
        }
        inner.stmt(body)
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<(), VerifyError> {
        match stmt {
            Stmt::Seq(stmts) => self.sequence(stmts),
            Stmt::For { var, extent, body, .. } => {
                let mut inner = self.clone();
                let _new = inner.bound.insert(*var);
                if let Some(range) = Interval::of_loop(*extent) {
                    inner.facts.insert_range(*var, range);
                }
                inner.stmt(body)
            }
            Stmt::If { condition, then, otherwise } => {
                self.index(condition.index)?;
                self.index(condition.bound)?;
                let mut inner = self.clone();
                let condition_agreement =
                    self.agreement_of(condition.index).max(self.agreement_of(condition.bound));
                inner.agreement = inner.agreement.max(condition_agreement);
                let mut failed = inner.clone();
                inner.facts.refine(self.kernel.exprs(), *condition);
                inner.stmt(then)?;
                otherwise.as_ref().map_or(Ok(()), |otherwise| failed.stmt(otherwise))
            }
            Stmt::Alloc { buffer, body } => self.alloc(*buffer, body),
            Stmt::Let { var, value, body } => self.binding(*var, *value, body),
            Stmt::LoadIndex { var, buffer, index, body } => {
                self.load_index(*var, (*buffer, *index), body)
            }
            Stmt::Store { buffer, index, value } => self.store(*buffer, *index, value),
            Stmt::Barrier => {
                if self.agreement == Agreement::Block {
                    Ok(())
                } else {
                    Err(VerifyError::DivergentBarrier)
                }
            }
            Stmt::Shuffle { target, target_index, source, source_index, .. } => {
                self.shuffle((*target, *target_index), (*source, *source_index))
            }
            Stmt::AsyncCopy { target, target_index, source, source_index, run, bounds } => {
                let ends = [(*target, *target_index), (*source, *source_index)];
                self.async_copy(ends, (*run, bounds))
            }
            Stmt::AsyncCommit | Stmt::AsyncWait { .. } => Ok(()),
            Stmt::FragmentFill { fragment, value } => self.fill(*fragment, *value),
            Stmt::FragmentLoad { fragment, source, at } => self.tile_load(*fragment, *source, *at),
            Stmt::Mma { instruction, a, b, accumulator } => {
                self.mma(*instruction, [*a, *b, *accumulator])
            }
            Stmt::FragmentEach { fragment, row, column, body } => {
                self.each(*fragment, [*row, *column], body)
            }
            Stmt::FragmentReduceRows { source, rows, .. } => self.reduce_rows([*source, *rows]),
            Stmt::FragmentUpdate { fragment, row, column, value } => {
                self.update(*fragment, [*row, *column], value)
            }
            Stmt::FragmentPack { source, target } => self.pack([*source, *target]),
        }
    }

    /// `body` with `var` bound to the integer at `index` of `buffer`.
    fn load_index(
        &self,
        var: VarId,
        (buffer, index): (BufferId, ExprId),
        body: &Stmt,
    ) -> Result<(), VerifyError> {
        self.load(buffer, index)?;
        let dtype = self.kernel.buffers()[buffer].dtype.get();
        if !matches!(dtype, DType::I32 | DType::I64) {
            let place = "an index load".to_owned();
            return Err(VerifyError::WrongType { place, expected: DType::I64, actual: dtype });
        }
        let mut inner = self.clone();
        let _new = inner.bound.insert(var);
        let _new = inner.loaded.insert(var, self.agreement_of_load(buffer, index));
        inner.stmt(body)
    }

    /// How far the threads agree on the integer at `index` of `buffer`: as
    /// far as on `index` where it is an input, which no thread changes.
    fn agreement_of_load(&self, buffer: BufferId, index: ExprId) -> Agreement {
        match self.kernel.buffers()[buffer].scope {
            MemScope::Global => self.agreement_of(index),
            _ => Agreement::Thread,
        }
    }

    /// `stmts` in order, each allocation reusing a buffer's bytes behind a
    /// barrier.
    fn sequence(&mut self, stmts: &[Stmt]) -> Result<(), VerifyError> {
        for (at, stmt) in stmts.iter().enumerate() {
            self.fenced(at.checked_sub(1).map(|before| &stmts[before]), stmt)?;
            self.stmt(stmt)?;
        }
        Ok(())
    }

    /// Fails where `stmt` allocates a buffer reusing another's bytes and
    /// `before`, the statement before it, is no barrier: a warp could still
    /// be reading the other buffer.
    fn fenced(&self, before: Option<&Stmt>, stmt: &Stmt) -> Result<(), VerifyError> {
        let Stmt::Alloc { buffer, .. } = stmt else { return Ok(()) };
        if self.kernel.reused(*buffer).is_none() || matches!(before, Some(Stmt::Barrier)) {
            return Ok(());
        }
        Err(VerifyError::ReuseUnfenced(self.kernel.buffers()[*buffer].name.clone()))
    }

    /// Fails unless `buffer`, if it reuses another's bytes, is no larger,
    /// and is allocated where that one is not.
    fn check_reuse(&self, buffer: BufferId) -> Result<(), VerifyError> {
        let Some(host) = self.kernel.reused(buffer) else { return Ok(()) };
        let bytes = |id: BufferId| {
            let found = &self.kernel.buffers()[id];
            found.size.get().saturating_mul(found.dtype.element_size().get())
        };
        let name = || self.kernel.buffers()[buffer].name.clone();
        let host_shared = matches!(self.kernel.buffers()[host].scope, MemScope::Shared { .. });
        if !host_shared || bytes(buffer) > bytes(host) {
            return Err(VerifyError::ReuseTooLarge(name()));
        }
        if self.allocated.contains(&host) {
            return Err(VerifyError::ReuseInsideHost(name()));
        }
        Ok(())
    }

    /// `body` with `buffer` allocated: a scratch buffer, and a fragment
    /// with room for its tile.
    fn alloc(&self, buffer: BufferId, body: &Stmt) -> Result<(), VerifyError> {
        self.check_reuse(buffer)?;
        let found = &self.kernel.buffers()[buffer];
        if found.scope == MemScope::Global {
            return Err(VerifyError::GlobalAllocated(found.name.clone()));
        }
        if let MemScope::Fragment(shape) = found.scope
            && found.size.get() < shape.rows.get().saturating_mul(shape.columns.get())
        {
            return Err(VerifyError::FragmentSize(found.name.clone()));
        }
        if let MemScope::Shared { swizzle: Some(swizzle) } = found.scope {
            let bytes = found.size.get().saturating_mul(found.dtype.element_size().get());
            if !bytes.is_multiple_of(swizzle.block_bytes()) {
                return Err(VerifyError::SwizzleLayout(found.name.clone()));
            }
        }
        let mut inner = self.clone();
        let _new = inner.allocated.insert(buffer);
        inner.stmt(body)
    }

    fn store(&self, buffer: BufferId, index: ExprId, value: &ValueExpr) -> Result<(), VerifyError> {
        let found = &self.kernel.buffers()[buffer];
        let input = self
            .kernel
            .params()
            .iter()
            .any(|param| param.buffer == buffer && param.access == Access::Read);
        if input {
            return Err(VerifyError::StoreToInput(found.name.clone()));
        }
        self.access(buffer, index)?;
        let actual = self.value(value)?;
        if actual == found.dtype.get() {
            Ok(())
        } else {
            Err(VerifyError::WrongType {
                place: format!("a store to {}", found.name),
                expected: found.dtype.get(),
                actual,
            })
        }
    }

    fn load(&self, buffer: BufferId, index: ExprId) -> Result<(), VerifyError> {
        let output = self
            .kernel
            .params()
            .iter()
            .any(|param| param.buffer == buffer && param.access == Access::Write);
        if output {
            return Err(VerifyError::LoadFromOutput(self.kernel.buffers()[buffer].name.clone()));
        }
        self.access(buffer, index)
    }

    /// Checks an access's index and, for a scratch buffer, that it is
    /// allocated here and the index stays within it.
    fn access(&self, buffer: BufferId, index: ExprId) -> Result<(), VerifyError> {
        self.access_run(buffer, index, Dim::new(1))
    }

    /// As `access`, for `run` adjacent elements from `index`.
    fn access_run(&self, buffer: BufferId, index: ExprId, run: Dim) -> Result<(), VerifyError> {
        self.index(index)?;
        let found = &self.kernel.buffers()[buffer];
        if found.scope == MemScope::Global {
            return Ok(());
        }
        if let MemScope::Fragment(_) = found.scope {
            return Err(VerifyError::FragmentAccess(found.name.clone()));
        }
        if !self.allocated.contains(&buffer) {
            return Err(VerifyError::NotAllocated(found.name.clone()));
        }
        let last =
            found.size.get().checked_sub(run.get()).and_then(|last| i64::try_from(last).ok());
        if self.stays_within(index, last) {
            Ok(())
        } else {
            Err(VerifyError::OutOfBounds(found.name.clone()))
        }
    }

    /// Whether `index` is provably from 0 to `last`, or where it is read is
    /// never reached; with no `last`, only the latter.
    fn stays_within(&self, index: ExprId, last: Option<i64>) -> bool {
        let bounds = self.facts.bounds(self.kernel.exprs(), index);
        bounds.zip(last).is_some_and(|(bounds, last)| bounds.min() >= 0 && bounds.max() <= last)
            || self.facts.unreachable(self.kernel.exprs(), index)
    }

    /// The type of the 4-bit integer in `half` of `pair`, after checking
    /// that `pair` is an `i8` and `half` is 0 or 1.
    fn int4(&self, pair: &ValueExpr, half: ExprId) -> Result<DType, VerifyError> {
        same_type("a pair of 4-bit integers", DType::I8, self.value(pair)?)?;
        self.index(half)?;
        if self.stays_within(half, Some(1)) { Ok(DType::I8) } else { Err(VerifyError::Int4Half) }
    }

    /// Checks that every variable `index` reads is bound.
    fn index(&self, index: ExprId) -> Result<(), VerifyError> {
        for var in self.kernel.exprs().vars(index) {
            if !self.bound.contains(&var) {
                let name = self
                    .kernel
                    .vars()
                    .get(var)
                    .map_or_else(|| VarName::new(format!("{var:?}")), |found| found.name().clone());
                return Err(VerifyError::UnboundVar(name));
            }
        }
        Ok(())
    }

    /// How far the threads agree on `index`: block indices and loop
    /// variables are the same across a block; `threadIdx.y` across a warp
    /// where `threadIdx.x`'s extent is whole warps, as warps take
    /// consecutive threads x fastest, and `threadIdx.z` where x and y
    /// together are; `threadIdx.x` may differ by thread; and a loaded index
    /// is the same wherever its position is.
    fn agreement_of(&self, index: ExprId) -> Agreement {
        let [x, y, _] = self.kernel.launch().block.map(|extent| u64::from(extent.get()));
        let whole_warps = |threads: u64| threads.is_multiple_of(u64::from(WARP_LANES));
        let of_var = |var: VarId| match self.kernel.vars().get(var) {
            Some(KernelVar::Thread { axis, .. }) => match axis {
                ThreadAxis::BlockX | ThreadAxis::BlockY | ThreadAxis::BlockZ => Agreement::Block,
                ThreadAxis::ThreadY if whole_warps(x) => Agreement::Warp,
                ThreadAxis::ThreadZ if whole_warps(x * y) => Agreement::Warp,
                ThreadAxis::ThreadX | ThreadAxis::ThreadY | ThreadAxis::ThreadZ => {
                    Agreement::Thread
                }
            },
            Some(KernelVar::Loaded(_)) => {
                self.loaded.get(&var).copied().unwrap_or(Agreement::Thread)
            }
            Some(KernelVar::Loop(_)) | None => Agreement::Block,
        };
        self.kernel.exprs().vars(index).into_iter().map(of_var).max().unwrap_or(Agreement::Block)
    }

    /// The type of `value`, after checking its loads, indices and operations.
    fn value(&self, value: &ValueExpr) -> Result<DType, VerifyError> {
        match value {
            ValueExpr::Load { buffer, index } => {
                self.load(*buffer, *index)?;
                Ok(self.kernel.buffers()[*buffer].dtype.get())
            }
            ValueExpr::Int4 { pair, half } => self.int4(pair, *half),
            ValueExpr::Const(scalar) => Ok(scalar.dtype()),
            ValueExpr::Element(fragment) => self.element(*fragment),
            ValueExpr::Aligned(tile) => self.aligned(*tile),
            ValueExpr::Index { index, dtype } => self.index(*index).map(|()| *dtype),
            ValueExpr::Unary(op, operand) => Ok(types::unary(*op, self.value(operand)?)?),
            ValueExpr::Binary(op, lhs, rhs) => {
                Ok(types::binary(*op, self.value(lhs)?, self.value(rhs)?)?)
            }
            ValueExpr::Cast { to, value, .. } => self.value(value).map(|_| *to),
            ValueExpr::MulAdd { lhs, rhs, addend } => {
                for operand in [lhs, rhs, addend] {
                    let actual = self.value(operand)?;
                    if actual != DType::F32 {
                        let place = "a multiply-add".to_owned();
                        return Err(VerifyError::WrongType { place, expected: DType::F32, actual });
                    }
                }
                Ok(DType::F32)
            }
            ValueExpr::Select { condition, then, otherwise } => {
                let condition = self.value(condition)?;
                if condition != DType::Bool {
                    return Err(VerifyError::WrongType {
                        place: "a select's condition".to_owned(),
                        expected: DType::Bool,
                        actual: condition,
                    });
                }
                let (then, otherwise) = (self.value(then)?, self.value(otherwise)?);
                if then == otherwise {
                    Ok(then)
                } else {
                    Err(VerifyError::WrongType {
                        place: "a select's second branch".to_owned(),
                        expected: then,
                        actual: otherwise,
                    })
                }
            }
        }
    }
}

#[cfg(test)]
mod async_tests;
#[cfg(test)]
mod fragment_math_tests;
#[cfg(test)]
mod fragment_tests;
#[cfg(test)]
mod shuffle_tests;
#[cfg(test)]
mod tests;

/// `actual` where `place` takes `expected`.
fn same_type(place: &str, expected: DType, actual: DType) -> Result<(), VerifyError> {
    if actual == expected {
        Ok(())
    } else {
        Err(VerifyError::WrongType { place: place.to_owned(), expected, actual })
    }
}
