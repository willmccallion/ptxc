//! Runs every thread of a block in lockstep between barriers.

use super::RunError;
use super::async_copy::InFlight;
use super::memory::Memory;
use super::ops;
use super::race::{GlobalWriters, PhaseLog};
use super::value::{Value, wrap};
use super::warp::{AtElement, warp_of};
use crate::expr::{ExprId, VarId};
use crate::schedule::ThreadAxis;
use crate::stmt::{BufferId, Condition, KernelVar, LoweredKernel, MemScope, Stmt, ValueExpr};
use ptxc_core::Dim;
use std::collections::{BTreeSet, HashMap};

/// One thread's variables and local buffers.
#[derive(Default)]
struct Thread {
    vars: HashMap<VarId, i64>,
    locals: HashMap<BufferId, Memory>,
}

/// The global state every block shares.
pub(super) struct Grid<'k> {
    pub(super) kernel: &'k LoweredKernel,
    pub(super) globals: HashMap<BufferId, Memory>,
    pub(super) writers: GlobalWriters,
}

/// One block running: its threads, shared memory, each warp's fragments
/// and the current phase.
pub(super) struct Block<'g, 'k> {
    pub(super) grid: &'g mut Grid<'k>,
    threads: Vec<Thread>,
    shared: HashMap<BufferId, Memory>,
    /// Each warp's fragments, by warp and buffer.
    fragments: HashMap<(usize, BufferId), Memory>,
    /// The element each enclosing `FragmentEach` or `FragmentUpdate` is at,
    /// innermost last.
    pub(super) elements: Vec<AtElement>,
    /// The copies the threads have started and not landed.
    pub(super) copies: InFlight,
    pub(super) phase: PhaseLog,
    first_thread: usize,
}

impl Grid<'_> {
    /// Runs block `block` of the grid, numbered x fastest.
    pub(super) fn run_block(&mut self, block: usize) -> Result<(), RunError> {
        let launch = self.kernel.launch();
        let dims =
            |extents: [u32; 3]| extents.map(|extent| usize::try_from(extent).unwrap_or(usize::MAX));
        let grid = dims(launch.grid.map(ptxc_target::BlockCount::get));
        let block_dims = dims(launch.block.map(ptxc_target::ThreadsPerBlock::get));
        let count = block_dims.iter().product::<usize>();
        let block_index = unflatten(block, grid);
        let threads = (0..count)
            .map(|thread| self.thread(block_index, unflatten(thread, block_dims)))
            .collect();
        let body = self.kernel.body();
        let mut running = Block {
            grid: self,
            threads,
            shared: HashMap::new(),
            fragments: HashMap::new(),
            elements: Vec::new(),
            copies: InFlight::default(),
            phase: PhaseLog::default(),
            first_thread: block * count,
        };
        let all: Vec<usize> = (0..count).collect();
        running.exec(body, &all)
    }

    /// A thread whose grid and block indices are bound.
    fn thread(&self, block: [usize; 3], thread: [usize; 3]) -> Thread {
        let mut vars = HashMap::new();
        for (var, definition) in self.kernel.vars().iter_enumerated() {
            let KernelVar::Thread { axis, .. } = definition else { continue };
            let index = match axis {
                ThreadAxis::BlockX => block[0],
                ThreadAxis::BlockY => block[1],
                ThreadAxis::BlockZ => block[2],
                ThreadAxis::ThreadX => thread[0],
                ThreadAxis::ThreadY => thread[1],
                ThreadAxis::ThreadZ => thread[2],
            };
            let _new = vars.insert(var, i64::try_from(index).unwrap_or(i64::MAX));
        }
        Thread { vars, locals: HashMap::new() }
    }
}

/// The x, y, z position of flat position `flat` in `dims`, x fastest.
fn unflatten(flat: usize, dims: [usize; 3]) -> [usize; 3] {
    let x = flat % dims[0].max(1);
    let y = (flat / dims[0].max(1)) % dims[1].max(1);
    let z = flat / (dims[0].max(1) * dims[1].max(1));
    [x, y, z]
}

impl Block<'_, '_> {
    /// Runs `stmt` on the `active` threads, statement by statement.
    /// Sets `var` to `value` in each of `active`'s threads.
    fn bind(&mut self, var: VarId, value: ExprId, active: &[usize]) -> Result<(), RunError> {
        for &thread in active {
            let bound = self.index(value, thread)?;
            let _previous = self.threads[thread].vars.insert(var, bound);
        }
        Ok(())
    }

    /// `active`'s threads for which `condition` holds, and the rest.
    fn split_on(
        &self,
        condition: Condition,
        active: &[usize],
    ) -> Result<(Vec<usize>, Vec<usize>), RunError> {
        let (mut taken, mut failed) = (Vec::new(), Vec::new());
        for &thread in active {
            if self.index(condition.index, thread)? < self.index(condition.bound, thread)? {
                taken.push(thread);
            } else {
                failed.push(thread);
            }
        }
        Ok((taken, failed))
    }

    pub(super) fn exec(&mut self, stmt: &Stmt, active: &[usize]) -> Result<(), RunError> {
        match stmt {
            Stmt::Seq(stmts) => stmts.iter().try_for_each(|stmt| self.exec(stmt, active)),
            Stmt::For { var, extent, body, .. } => self.run_loop(*var, *extent, body, active),
            Stmt::If { condition, then, otherwise } => {
                let (taken, failed) = self.split_on(*condition, active)?;
                self.exec(then, &taken)?;
                otherwise.as_ref().map_or(Ok(()), |otherwise| self.exec(otherwise, &failed))
            }
            Stmt::Alloc { buffer, body } => self.alloc(*buffer, body, active),
            Stmt::Let { var, value, body } => {
                self.bind(*var, *value, active)?;
                self.exec(body, active)
            }
            Stmt::LoadIndex { var, buffer, index, body } => {
                self.load_indices(*var, (*buffer, *index), active)?;
                self.exec(body, active)
            }
            Stmt::Store { buffer, index, value } => {
                self.store_each((*buffer, *index), value, active)
            }
            Stmt::Barrier => self.barrier(active),
            Stmt::Shuffle { target, target_index, source, source_index, partner } => {
                let ends = ((*target, *target_index), (*source, *source_index));
                self.shuffle(ends, *partner, active)
            }
            Stmt::AsyncCopy { target, target_index, source, source_index, run, bounds } => {
                let ends = [(*target, *target_index), (*source, *source_index)];
                self.start_copies(ends, (*run, bounds), active)
            }
            Stmt::AsyncCommit => {
                self.commit_copies(active);
                Ok(())
            }
            Stmt::AsyncWait { pending } => self.land_copies(*pending, active),
            Stmt::FragmentFill { fragment, value } => self.fill(*fragment, *value, active),
            Stmt::FragmentLoad { fragment, source, at } => {
                self.load_tile(*fragment, (*source, *at), active)
            }
            Stmt::Mma { instruction, a, b, accumulator } => {
                self.mma(*instruction, [*a, *b, *accumulator], active)
            }
            Stmt::FragmentEach { fragment, row, column, body } => {
                self.each_element(*fragment, [*row, *column], body, active)
            }
            Stmt::FragmentReduceRows { op, source, rows } => {
                self.reduce_rows(*op, [*source, *rows], active)
            }
            Stmt::FragmentUpdate { fragment, row, column, value } => {
                self.update(*fragment, [*row, *column], value, active)
            }
            Stmt::FragmentPack { source, target } => self.pack([*source, *target], active),
        }
    }

    /// `body` once for each value of `var` from 0 to `extent - 1`.
    fn run_loop(
        &mut self,
        var: VarId,
        extent: Dim,
        body: &Stmt,
        active: &[usize],
    ) -> Result<(), RunError> {
        for value in 0..extent.get() {
            for &thread in active {
                let _previous =
                    self.threads[thread].vars.insert(var, i64::try_from(value).unwrap_or(i64::MAX));
            }
            self.exec(body, active)?;
        }
        Ok(())
    }

    /// Binds `var`, in each active thread, to the integer at `index` of
    /// `buffer`.
    fn load_indices(
        &mut self,
        var: VarId,
        (buffer, index): (BufferId, ExprId),
        active: &[usize],
    ) -> Result<(), RunError> {
        for &thread in active {
            let position = self.index(index, thread)?;
            let loaded = self.load(buffer, position, thread)?.int();
            let _previous = self.threads[thread].vars.insert(var, loaded);
        }
        Ok(())
    }

    /// Stores `value`, as each active thread computes it, at `index` of
    /// `buffer`.
    fn store_each(
        &mut self,
        (buffer, index): (BufferId, ExprId),
        value: &ValueExpr,
        active: &[usize],
    ) -> Result<(), RunError> {
        for &thread in active {
            let position = self.index(index, thread)?;
            let stored = self.value(value, thread)?;
            self.store(buffer, position, stored, thread)?;
        }
        Ok(())
    }

    /// Ends the phase, which every thread of the block must reach.
    fn barrier(&mut self, active: &[usize]) -> Result<(), RunError> {
        if active.len() != self.threads.len() {
            return Err(RunError::DivergentBarrier);
        }
        self.phase.clear();
        Ok(())
    }

    /// Binds `var` to `value` in thread `thread`.
    pub(super) fn set_var(&mut self, thread: usize, var: VarId, value: i64) {
        let _previous = self.threads[thread].vars.insert(var, value);
    }

    /// Runs `body` with `buffer` allocated: once for the block if shared,
    /// once per warp of the active threads if a fragment, and once per
    /// active thread if local.
    fn alloc(&mut self, buffer: BufferId, body: &Stmt, active: &[usize]) -> Result<(), RunError> {
        let found = &self.grid.kernel.buffers()[buffer];
        let size = usize::try_from(found.size.get()).unwrap_or(usize::MAX);
        let fresh = Memory::unset(found.name.clone(), size);
        if let MemScope::Shared { swizzle } = found.scope {
            let laid_out = match swizzle {
                Some(swizzle) => fresh.swizzled(swizzle, found.dtype.element_size().get()),
                None => fresh,
            };
            let _previous = self.shared.insert(buffer, laid_out);
            let result = self.exec(body, active).and_then(|()| self.all_landed(buffer));
            let _freed = self.shared.remove(&buffer);
            return result;
        }
        if let MemScope::Fragment(_) = found.scope {
            let warps: BTreeSet<usize> = active.iter().map(|&thread| warp_of(thread)).collect();
            for &warp in &warps {
                let _previous = self.fragments.insert((warp, buffer), fresh.clone());
            }
            let result = self.exec(body, active);
            for warp in warps {
                let _freed = self.fragments.remove(&(warp, buffer));
            }
            return result;
        }
        for &thread in active {
            let _previous = self.threads[thread].locals.insert(buffer, fresh.clone());
        }
        let result = self.exec(body, active);
        for &thread in active {
            let _freed = self.threads[thread].locals.remove(&buffer);
        }
        result
    }

    pub(super) fn index(&self, index: ExprId, thread: usize) -> Result<i64, RunError> {
        let vars = &self.threads[thread].vars;
        self.grid
            .kernel
            .exprs()
            .evaluate(index, &|var| vars.get(&var).copied())
            .ok_or(RunError::Index)
    }

    fn memory(&mut self, buffer: BufferId, thread: usize) -> Result<&mut Memory, RunError> {
        let found = &self.grid.kernel.buffers()[buffer];
        let memory = match found.scope {
            MemScope::Global => self.grid.globals.get_mut(&buffer),
            MemScope::Shared { .. } => self.shared.get_mut(&buffer),
            MemScope::Local => self.threads[thread].locals.get_mut(&buffer),
            MemScope::Fragment(_) => self.fragments.get_mut(&(warp_of(thread), buffer)),
        };
        memory.ok_or_else(|| RunError::NotAllocated(found.name.clone()))
    }

    pub(super) fn load(
        &mut self,
        buffer: BufferId,
        index: i64,
        thread: usize,
    ) -> Result<Value, RunError> {
        self.settled(buffer, index)?;
        let value = self.memory(buffer, thread)?.read(index)?;
        if matches!(self.grid.kernel.buffers()[buffer].scope, MemScope::Shared { .. }) {
            let name = self.grid.kernel.buffers()[buffer].name.clone();
            self.phase.read(buffer, &name, index, thread)?;
        }
        Ok(value)
    }

    pub(super) fn store(
        &mut self,
        buffer: BufferId,
        index: i64,
        value: Value,
        thread: usize,
    ) -> Result<(), RunError> {
        self.settled(buffer, index)?;
        self.memory(buffer, thread)?.write(index, value)?;
        let found = &self.grid.kernel.buffers()[buffer];
        let name = found.name.clone();
        match found.scope {
            MemScope::Shared { .. } => self.phase.write(buffer, &name, index, thread),
            MemScope::Global => {
                self.grid.writers.write(buffer, &name, index, self.first_thread + thread)
            }
            MemScope::Local | MemScope::Fragment(_) => Ok(()),
        }
    }

    /// `value` for one thread, each operation rounded to its type.
    pub(super) fn value(&mut self, value: &ValueExpr, thread: usize) -> Result<Value, RunError> {
        let buffers = self.grid.kernel.buffers();
        Ok(match value {
            ValueExpr::Load { buffer, index } => {
                let position = self.index(*index, thread)?;
                self.load(*buffer, position, thread)?
            }
            ValueExpr::Int4 { pair, half } => {
                let half = self.index(*half, thread)?;
                ops::int4(self.value(pair, thread)?, half)
            }
            ValueExpr::Const(scalar) => Value::of_scalar(*scalar),
            ValueExpr::Element(fragment) => self.element(*fragment, thread)?,
            ValueExpr::Aligned(tile) => self.aligned(*tile, thread)?,
            ValueExpr::Index { index, dtype } => {
                wrap(i128::from(self.index(*index, thread)?), *dtype)
            }
            ValueExpr::Unary(op, operand) => {
                let dtype = operand.dtype(buffers);
                ops::unary(*op, self.value(operand, thread)?, dtype)
            }
            ValueExpr::Binary(op, lhs, rhs) => {
                let dtype = lhs.dtype(buffers);
                let (lhs, rhs) = (self.value(lhs, thread)?, self.value(rhs, thread)?);
                ops::binary(*op, lhs, rhs, dtype)?
            }
            ValueExpr::Cast { to, overflow, value } => {
                let from = value.dtype(buffers);
                ops::cast(self.value(value, thread)?, from, *to, *overflow)
            }
            ValueExpr::Select { condition, then, otherwise } => {
                let condition = self.value(condition, thread)?.bool();
                let (then, otherwise) = (self.value(then, thread)?, self.value(otherwise, thread)?);
                if condition { then } else { otherwise }
            }
            ValueExpr::MulAdd { lhs, rhs, addend } => {
                let (lhs, rhs) = (self.value(lhs, thread)?, self.value(rhs, thread)?);
                ops::mul_add(lhs, rhs, self.value(addend, thread)?)
            }
        })
    }
}
