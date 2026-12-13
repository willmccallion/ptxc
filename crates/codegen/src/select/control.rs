//! Selects loops, branches and barriers.

use super::{CodegenError, Selector, hoist};
use crate::ast::{B64, Compare, CvtMode, PtxType, Reg, Signedness, Special, Value};
use ptxc_core::Dim;
use ptxc_loop::{
    BufferId, Condition, ExprId, ForKind, Interval, KernelVar, Stmt, ThreadAxis, ValueExpr, VarId,
};

const fn special(axis: ThreadAxis) -> Special {
    match axis {
        ThreadAxis::BlockX => Special::BlockX,
        ThreadAxis::BlockY => Special::BlockY,
        ThreadAxis::BlockZ => Special::BlockZ,
        ThreadAxis::ThreadX => Special::ThreadX,
        ThreadAxis::ThreadY => Special::ThreadY,
        ThreadAxis::ThreadZ => Special::ThreadZ,
    }
}

impl Selector<'_> {
    /// Binds every grid and block index the kernel reads, as `s64`.
    pub(super) fn thread_indices(&mut self) {
        let thread_vars: Vec<_> = self
            .kernel
            .vars()
            .iter_enumerated()
            .filter_map(|(var, definition)| match definition {
                KernelVar::Thread { axis, .. } => Some((var, *axis)),
                KernelVar::Loop(_) | KernelVar::Loaded(_) => None,
            })
            .collect();
        for (var, axis) in thread_vars {
            let position = self.builder.special(special(axis));
            let wide: Reg<B64> =
                self.builder.convert(CvtMode::Plain, (PtxType::S64, PtxType::U32), position.into());
            let _new = self.vars.insert(var, wide);
        }
    }

    /// Emits `stmt`.
    pub(super) fn statement(&mut self, stmt: &Stmt) -> Result<(), CodegenError> {
        match stmt {
            Stmt::Seq(stmts) => stmts.iter().try_for_each(|stmt| self.statement(stmt)),
            Stmt::For { var, extent, kind: ForKind::Vectorized, body }
                if self.vector_copy(*var, *extent, body)? =>
            {
                Ok(())
            }
            Stmt::For { var, extent, body, .. } => self.for_loop(*var, *extent, body),
            Stmt::If { condition, then, otherwise } => {
                self.guarded(*condition, then, otherwise.as_deref())
            }
            Stmt::Alloc { buffer, body } => {
                self.declare(*buffer)?;
                self.statement(body)
            }
            Stmt::Let { var, value, body } => self.bound(*var, *value, body),
            Stmt::LoadIndex { var, buffer, index, body } => {
                let loaded = self.load_index(*buffer, *index)?;
                let _previous = self.vars.insert(*var, loaded);
                self.statement(body)
            }
            Stmt::Store { buffer, index, value } => self.store_value(*buffer, *index, value),
            Stmt::Barrier => {
                self.builder.barrier();
                self.known.forget_values();
                Ok(())
            }
            Stmt::ShuffleDown { target, target_index, source, source_index, offset } => {
                self.shuffle_down(((*target, *target_index), (*source, *source_index)), *offset)
            }
            Stmt::AsyncCopy { target, target_index, source, source_index, run, bounds } => {
                let ends = [(*target, *target_index), (*source, *source_index)];
                self.async_copy(ends, (*run, bounds))
            }
            Stmt::AsyncCommit => {
                self.builder.commit_copies();
                Ok(())
            }
            Stmt::AsyncWait { pending } => {
                self.wait_copies(*pending);
                Ok(())
            }
            Stmt::FragmentFill { fragment, value } => self.fill_fragment(*fragment, *value),
            Stmt::FragmentLoad { fragment, source, at } => {
                self.load_fragment(*fragment, (*source, *at))
            }
            Stmt::Mma { instruction, a, b, accumulator } => {
                self.mma(*instruction, [*a, *b, *accumulator])
            }
            Stmt::FragmentEach { fragment, row, column, body } => {
                self.each_element(*fragment, [*row, *column], body)
            }
            Stmt::FragmentReduceRows { op, source, rows } => {
                self.reduce_rows(*op, [*source, *rows])
            }
            Stmt::FragmentUpdate { fragment, row, column, value } => {
                self.update_fragment(*fragment, [*row, *column], value)
            }
            Stmt::FragmentPack { source, target } => self.pack(*source, *target),
        }
    }

    /// Stores `value` at `index` of `buffer`.
    fn store_value(
        &mut self,
        buffer: BufferId,
        index: ExprId,
        value: &ValueExpr,
    ) -> Result<(), CodegenError> {
        let value = self.value(value)?;
        self.store(buffer, index, value)?;
        self.known.forget_reads_of(buffer);
        Ok(())
    }

    /// `then`, skipped where `condition` fails.
    /// `body` with `var` holding the index `value`. `generate` unrolls
    /// first, which substitutes every `Let`'s value, so none reaches here
    /// from it; a `Let` is still selected as its meaning says.
    fn bound(&mut self, var: VarId, value: ExprId, body: &Stmt) -> Result<(), CodegenError> {
        if let Some(range) = self.kernel.exprs().bounds(value, &self.ranges) {
            self.ranges.insert(var, range);
        }
        let bound = self.index(value)?;
        let _previous = self.vars.insert(var, bound);
        self.statement(body)
    }

    fn guarded(
        &mut self,
        condition: Condition,
        then: &Stmt,
        otherwise: Option<&Stmt>,
    ) -> Result<(), CodegenError> {
        let index = self.index(condition.index)?;
        let bound = self.index_operand(condition.bound)?;
        let outside =
            self.builder.compare_int(Compare::Ge, Signedness::Signed, index.into(), bound);
        let skip = self.builder.label();
        self.builder.branch(skip, Some((outside, true)));
        let outer = self.known.clone();
        self.statement(then)?;
        self.known.leave(outer.clone());
        if let Some(otherwise) = otherwise {
            let end = self.builder.label();
            self.builder.branch(end, None);
            self.builder.place(skip);
            self.statement(otherwise)?;
            self.builder.place(end);
        } else {
            self.builder.place(skip);
        }
        self.known.leave(outer);
        Ok(())
    }

    /// A counted loop over `body`, `var` from 0 to `extent - 1`.
    fn for_loop(&mut self, var: VarId, extent: Dim, body: &Stmt) -> Result<(), CodegenError> {
        // NOTE: a vectorized loop that is not a run copy runs as a serial
        // one; vector arithmetic is not selected yet. Unrolled loops never
        // reach here: `generate` expands them first.
        if let Some(range) = Interval::of_loop(extent) {
            self.ranges.insert(var, range);
        }
        let extent = i64::try_from(extent.get()).map_err(|_| CodegenError::TooLarge)?;
        let counter = self.builder.variable();
        self.builder.assign(counter, PtxType::S64, Value::<B64>::int(0));
        let _previous = self.vars.insert(var, counter.reg());
        let depth =
            u32::try_from(self.loop_depths.len() + 1).map_err(|_| CodegenError::TooLarge)?;
        let _outer = self.loop_depths.insert(var, depth);
        self.hoist_addresses(body, depth)?;
        let outer = self.known.clone();
        self.known.forget_values();
        let (top, exit) = (self.builder.label(), self.builder.label());
        self.builder.place(top);
        let done = self.builder.compare_int(
            Compare::Ge,
            Signedness::Signed,
            counter.reg().into(),
            Value::<B64>::int(extent),
        );
        self.builder.branch(exit, Some((done, true)));
        for invariant in hoist::invariant_indices(self.kernel, body) {
            let _held = self.index(invariant)?;
        }
        self.statement(body)?;
        self.builder.increment(counter);
        self.builder.branch(top, None);
        self.builder.place(exit);
        let _depth = self.loop_depths.remove(&var);
        self.known.leave(outer);
        Ok(())
    }
}
