//! Selects a vectorized loop that copies or clears a run of adjacent
//! elements as one access, `.v4.b32` for 16 bytes, `.v2.b32` for 8 and
//! `.b32` for 4, where every access the run makes starts aligned to its size, as a
//! staged tile's fill makes them. A run copied into a local array held in
//! registers loads straight into the array's registers, and one copied out
//! of such an array stores straight from them.

use super::alignment::{step, twos};
use super::memory::place_in;
use super::registers::WORD_BYTES;
use super::{CodegenError, Selector};
use crate::ast::{B32, B64, PtxType, Reg, Value};
use ptxc_core::Dim;
use ptxc_loop::{BufferId, Constant, ExprId, LoweredKernel, Stmt, ValueExpr, VarId};

/// A vectorized loop's run, as one vector access.
#[derive(Clone, Copy, Debug)]
pub(super) struct VectorRun {
    /// The buffer stored to, and the index its run starts at with the
    /// loop's variable at 0.
    pub(super) target: (BufferId, ExprId),
    /// The buffer loaded from, and its index likewise, or none for a run
    /// of zeros.
    pub(super) source: Option<(BufferId, ExprId)>,
    /// The 4-byte words of the run.
    words: u64,
}

/// The run that `body`, run for each `var` below `extent`, copies as one
/// vector access, if it can: `body` must store into `extent` adjacent
/// elements, of 4, 8 or 16 bytes in all, either each loaded from adjacent
/// elements of a buffer, which verification makes its type, or zero. A
/// local source is never held in registers, as its index is not constant.
pub(super) fn vector_run(
    kernel: &LoweredKernel,
    (var, extent): (VarId, Dim),
    body: &Stmt,
) -> Option<VectorRun> {
    let Stmt::Store { buffer: target, index, value } = only(body) else { return None };
    let dtype = kernel.buffers()[*target].dtype;
    let bytes = extent.get() * dtype.element_size().get();
    if !matches!(bytes, 4 | 8 | 16) {
        return None;
    }
    let source = match value {
        ValueExpr::Load { buffer, index } => Some((*buffer, *index)),
        ValueExpr::Const(scalar) if all_bits_zero(scalar.constant()) => None,
        _ => return None,
    };
    let exprs = kernel.exprs();
    let element_twos = dtype.element_size().get().trailing_zeros();
    let mut indices = std::iter::once(*index).chain(source.map(|(_, from)| from));
    let usable = indices.all(|at| {
        step(exprs, at, var) == Some(1)
            && twos(exprs, at, Some(var)) + element_twos >= bytes.trailing_zeros()
    });
    usable.then_some(VectorRun { target: (*target, *index), source, words: bytes / WORD_BYTES })
}

impl Selector<'_> {
    /// Emits `body`, run for each `var` below `extent`, as one vector load
    /// and store, and says whether it could (see `vector_run`).
    pub(super) fn vector_copy(
        &mut self,
        var: VarId,
        extent: Dim,
        body: &Stmt,
    ) -> Result<bool, CodegenError> {
        let Some(run) = vector_run(self.kernel, (var, extent), body) else { return Ok(false) };
        self.copy_run(var, run)?;
        Ok(true)
    }

    /// The run's words from its source's element at `var` = 0, or zeros
    /// without one, stored to its target's.
    fn copy_run(&mut self, var: VarId, run: VectorRun) -> Result<(), CodegenError> {
        let first = self.builder.mov(PtxType::S64, Value::<B64>::int(0));
        let _previous = self.vars.insert(var, first);
        let values: Vec<Reg<B32>> = if let Some((buffer, from)) = run.source {
            if self.registers.contains(&buffer) {
                self.read_registers(var, (buffer, from), run.words)?
            } else {
                let (space, addr) = self.memory_element(buffer, from)?;
                self.builder.load_vector(space, addr, run.words)
            }
        } else {
            let zero = self.builder.mov(PtxType::B32, Value::<B32>::int(0));
            (0..run.words).map(|_| zero).collect()
        };
        let (target, index) = run.target;
        if self.registers.contains(&target) {
            self.write_registers(var, run.target, &values)?;
        } else {
            let (space, addr) = self.memory_element(target, index)?;
            self.builder.store_vector(space, addr, &values);
        }
        self.known.forget_reads_of(target);
        Ok(())
    }

    /// The registers of `source`'s array from the element at `index` with
    /// `var` at 0, a constant once unrolled: `words` of them.
    fn read_registers(
        &mut self,
        var: VarId,
        (source, index): (BufferId, ExprId),
        words: u64,
    ) -> Result<Vec<Reg<B32>>, CodegenError> {
        let start = self.register_start(var, (source, index))?;
        let storage = self.storage.get(&source).ok_or(CodegenError::Unbound)?.clone();
        (0..words)
            .map(|word| {
                let offset =
                    i64::try_from(start + word * WORD_BYTES).map_err(|_| CodegenError::TooLarge)?;
                self.read(&place_in(&storage, offset)?, PtxType::B32)
            })
            .collect()
    }

    /// The byte of `buffer`'s array its element at `index` starts at, with
    /// `var` at 0, a constant once unrolled.
    fn register_start(
        &self,
        var: VarId,
        (buffer, index): (BufferId, ExprId),
    ) -> Result<u64, CodegenError> {
        let element = first_element(self.kernel, var, index).ok_or(CodegenError::Unbound)?;
        let size = self.kernel.buffers()[buffer].dtype.element_size().get();
        element.checked_mul(size).ok_or(CodegenError::TooLarge)
    }

    /// Sets the registers of `target`'s array from the element at `index`
    /// with `var` at 0, a constant once unrolled, to `values`, a word each.
    fn write_registers(
        &mut self,
        var: VarId,
        (target, index): (BufferId, ExprId),
        values: &[Reg<B32>],
    ) -> Result<(), CodegenError> {
        let start = self.register_start(var, (target, index))?;
        let storage = self.storage.get(&target).ok_or(CodegenError::Unbound)?.clone();
        for (word, &value) in (0_u64..).zip(values) {
            let offset =
                i64::try_from(start + word * WORD_BYTES).map_err(|_| CodegenError::TooLarge)?;
            let place = place_in(&storage, offset)?;
            self.write(&place, PtxType::B32, value)?;
        }
        Ok(())
    }
}

/// The element `index` reaches with `var` at 0, if that is a constant: the
/// first of a run a vectorized loop over `var` stores to.
pub(super) fn first_element(kernel: &LoweredKernel, var: VarId, index: ExprId) -> Option<u64> {
    let at_zero = |found: VarId| (found == var).then_some(0);
    u64::try_from(kernel.exprs().evaluate(index, &at_zero)?).ok()
}

/// `stmt`, or the one statement a sequence of one holds.
fn only(stmt: &Stmt) -> &Stmt {
    match stmt {
        Stmt::Seq(stmts) if stmts.len() == 1 => only(&stmts[0]),
        other => other,
    }
}

/// Whether `constant` is stored as all zero bits: not `-0.0`.
const fn all_bits_zero(constant: Constant) -> bool {
    match constant {
        Constant::Float(value) => value.to_bits() == 0,
        Constant::Int(value) => value == 0,
        // NOTE: bool clears are never vectorized; no staged tile holds bools.
        Constant::Bool(_) => false,
    }
}
