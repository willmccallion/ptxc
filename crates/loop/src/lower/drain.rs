//! A tensorized product's output written through shared memory, as
//! CUTLASS's epilogue writes a tile (D151). For each chunk of the block's
//! rows the warps store their accumulators to a shared tile; after a
//! barrier the block's threads each take runs of adjacent output elements:
//! a run's accumulators, and its elements of each input the output reads
//! one apart along the run, such as a residual or a per-column bias, are
//! copied to registers by vector loads, each element is computed through
//! the output's expression, and the run is stored by vector stores. A
//! second barrier lets the next chunk reuse the tile.

use super::context::Lowerer;
use crate::compute::VarName;
use crate::expr::{Expr, ExprId, Interval, LinearSum, VarId};
use crate::schedule::{LoopId, ROW_PADDING_WORDS, StagedTile, ThreadAxis};
use crate::stmt::{
    BufferId, Condition, ForKind, FragmentTile, KernelVar, MemScope, Stmt, ValueExpr,
};
use ptxc_core::{ByteDType, Dim, Idx};
use std::collections::HashMap;

/// The bytes one vector load or store moves: `.v4.b32`.
const VECTOR_BYTES: u64 = 16;

/// A staged write-back's tile as its drain walks it.
struct Drain {
    /// The loops over one chunk's rows, outermost first.
    rows: Vec<LoopId>,
    /// The loops over the block's columns, outermost first.
    columns: Vec<LoopId>,
    /// The elements of a run.
    run: u64,
    /// The shared tile of one chunk's accumulators, its rows `stride`
    /// apart.
    shared: BufferId,
    stride: u64,
}

/// Where one run of a chunk lies.
struct RunPlace {
    /// Its row of the chunk.
    row: ExprId,
    /// Its first column of the block's tile.
    first: ExprId,
    /// Each row loop's, and each chunk's warp loop's, value at the run.
    values: HashMap<VarId, ExprId>,
    /// `values` with each column loop at the tile's first column.
    origin: HashMap<VarId, ExprId>,
    /// The output position of the run's first element.
    start: ExprId,
    /// The variable over the run's elements, and its expression.
    element: VarId,
    element_index: ExprId,
}

/// What a chunk is: each chunk loop's variable's value in it, for the
/// loops over the warps, and for each warp loop the condition that a
/// warp's own index is the chunk's.
struct Chunk {
    warps: HashMap<VarId, ExprId>,
    own: Vec<Condition>,
}

impl Lowerer<'_, '_> {
    /// `accumulator`'s tiles written through shared memory over `staged`,
    /// the warp's tiles being the points of `tiles`.
    pub(super) fn staged_write_back(
        &mut self,
        (staged, [m, n]): (&StagedTile, [LoopId; 2]),
        accumulator: FragmentTile,
        tiles: &[LoopId],
    ) -> Stmt {
        let drain = self.drain(staged, accumulator);
        let (chunk, wrap) = self.chunks(staged);
        let columns: Vec<LoopId> =
            tiles.iter().copied().filter(|id| !staged.chunks.contains(id)).collect();
        let body = Stmt::Seq(vec![
            self.stage_chunk(&drain, (accumulator, [m, n]), (&columns, &chunk)),
            Stmt::Barrier,
            self.drain_chunk(&drain, staged, &chunk),
            Stmt::Barrier,
        ]);
        let body = wrap.into_iter().rev().fold(body, |body, (var, extent, kind)| Stmt::For {
            var,
            extent,
            kind,
            body: Box::new(body),
        });
        let reuses = staged.reuses;
        let staged = Stmt::Alloc { buffer: drain.shared, body: Box::new(body) };
        let Some(cache) = reuses else { return staged };
        let host = self.tiles[cache].buffer;
        let _new = self.kernel.reuses.insert(drain.shared, host);
        // The reduction's last copies to the host land, and its warps finish
        // reading it, before any warp overwrites its bytes.
        Stmt::Seq(vec![Stmt::AsyncWait { pending: 0 }, Stmt::Barrier, staged])
    }

    /// The drain of `staged`, its shared tile holding `accumulator`'s type.
    fn drain(&mut self, staged: &StagedTile, accumulator: FragmentTile) -> Drain {
        let dtype = self.kernel.buffers[accumulator.buffer].dtype;
        let stride = staged.column_count(self.tree) + ROW_PADDING_WORDS;
        let size = staged.row_count(self.tree) * stride;
        let scope = MemScope::Shared { swizzle: None };
        Drain {
            rows: staged.rows.clone(),
            columns: staged.columns.iter().rev().copied().collect(),
            run: staged.run.get(),
            shared: self.scratch("staged", dtype.get(), scope, size),
            stride,
        }
    }

    /// The chunk loops of `staged` as the loops a chunk is a point of: a
    /// tile loop runs unrolled as its own variable, so the accumulators'
    /// fragments stay at constant indices in registers, and a warp loop
    /// serially as a new one the warps' own index is compared with.
    /// Returns the chunk and the loops, outermost first.
    fn chunks(&mut self, staged: &StagedTile) -> (Chunk, Vec<(VarId, Dim, ForKind)>) {
        let mut chunk = Chunk { warps: HashMap::new(), own: Vec::new() };
        let mut loops = Vec::new();
        for &id in &staged.chunks {
            let found = &self.tree.loops()[id];
            let (extent, own) = (found.extent, VarId::new(id.index()));
            if !found.annotation.is_thread() {
                loops.push((own, extent, ForKind::Unrolled));
                continue;
            }
            let name = VarName::new(format!("{}_chunk", found.name));
            let (var, value) = self.drain_var(name, extent);
            let warp = self.kernel.exprs.var(own);
            chunk.own.extend(self.equal(warp, value));
            let _new = chunk.warps.insert(own, value);
            loops.push((var, extent, ForKind::Serial));
        }
        (chunk, loops)
    }

    /// The warps storing the chunk's accumulators to the shared tile, each
    /// element at its row of the chunk and column of the block's tile.
    fn stage_chunk(
        &mut self,
        drain: &Drain,
        (accumulator, [m, n]): (FragmentTile, [LoopId; 2]),
        (columns, chunk): (&[LoopId], &Chunk),
    ) -> Stmt {
        let row = self.mixed_radix(&drain.rows);
        let column = self.mixed_radix(&drain.columns);
        let index = self.staged_position(drain, row, column);
        let store = Stmt::Store {
            buffer: drain.shared,
            index,
            value: ValueExpr::Element(accumulator.buffer),
        };
        let each = Stmt::FragmentEach {
            fragment: accumulator,
            row: VarId::new(m.index()),
            column: VarId::new(n.index()),
            body: Box::new(store),
        };
        let stored = self.wrap_loops(columns, each);
        chunk.own.iter().rev().fold(stored, |body, &condition| Stmt::If {
            condition,
            then: Box::new(body),
            otherwise: None,
        })
    }

    /// The block's threads each taking runs of the chunk, run `r` by thread
    /// `r mod T` in round `r div T`.
    fn drain_chunk(&mut self, drain: &Drain, staged: &StagedTile, chunk: &Chunk) -> Stmt {
        let runs = staged.row_count(self.tree) * staged.column_count(self.tree) / drain.run;
        let axes = [ThreadAxis::ThreadX, ThreadAxis::ThreadY, ThreadAxis::ThreadZ];
        let threads: u64 = axes.iter().map(|&axis| self.tree.axis_extent(axis)).product();
        let rounds = Dim::new(runs.div_ceil(threads));
        let (round_var, round) = if rounds.get() == 1 {
            (None, self.constant(0))
        } else {
            let (var, value) = self.drain_var(VarName::new("staged_round"), rounds);
            (Some(var), value)
        };
        let thread_run = self.tile_element(round, rounds);
        let name = VarName::new("staged_run");
        let (run_var, run) = self.drain_var(name, Dim::new(rounds.get() * threads));
        let body = self.drain_run(drain, staged, (run, chunk));
        // Bound to a variable, so the guard below bounds every index the run
        // makes, where threads outnumber the runs.
        let body = self.within(run, Dim::new(runs), body);
        let body = Stmt::Let { var: run_var, value: thread_run, body: Box::new(body) };
        match round_var {
            Some(var) => {
                Stmt::For { var, extent: rounds, kind: ForKind::Serial, body: Box::new(body) }
            }
            None => body,
        }
    }

    /// One run, `run` of the chunk: its accumulators and inputs copied to
    /// registers, each element computed, and the run stored, where the
    /// output's guards hold at its first element; every element of a run
    /// lies inside or outside together, as validation found a run divides
    /// the columns.
    fn drain_run(
        &mut self,
        drain: &Drain,
        staged: &StagedTile,
        (run, chunk): (ExprId, &Chunk),
    ) -> Stmt {
        let place = self.run_place(drain, staged, (run, chunk));
        let (copies, mut locals, value) = self.run_inputs(drain, &place);
        let (outputs, compute) = self.run_elements(drain, &place, &value);
        let output = (self.outputs[0], self.compute.outputs()[0].dtype);
        let zero = self.constant(0);
        let store =
            self.vector_copy((output.0, Some(place.start)), (outputs, zero), (drain.run, output.1));
        let body = Stmt::Seq([copies, vec![compute, store]].concat());
        locals.push(outputs);
        let body = locals
            .into_iter()
            .fold(body, |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) });
        let first_columns = self.column_values(drain, place.first);
        let at_first = with_columns_at(&place.values, first_columns);
        let guards = self.run_guards(&at_first);
        guards.into_iter().rev().fold(body, |body, condition| Stmt::If {
            condition,
            then: Box::new(body),
            otherwise: None,
        })
    }

    /// Where `run` of the chunk lies: its row of the chunk, from which each
    /// row loop's value, and its first column of the block's tile.
    fn run_place(
        &mut self,
        drain: &Drain,
        staged: &StagedTile,
        (run, chunk): (ExprId, &Chunk),
    ) -> RunPlace {
        let per_row = self.extent(Dim::new(staged.column_count(self.tree) / drain.run));
        let row = self.kernel.exprs.floor_div(run, per_row);
        let row = self.simplify(row);
        let first = self.kernel.exprs.floor_mod(run, per_row);
        let length = self.extent(Dim::new(drain.run));
        let first = self.kernel.exprs.mul(first, length);
        let first = self.simplify(first);
        let mut values = chunk.warps.clone();
        let row_extents: Vec<Dim> =
            drain.rows.iter().map(|&id| self.tree.loops()[id].extent).collect();
        for (&id, coordinate) in drain.rows.iter().zip(self.delinearize(row, &row_extents)) {
            let _new = values.insert(VarId::new(id.index()), coordinate);
        }
        let zero = self.constant(0);
        let origin_columns = self.column_values(drain, zero);
        let origin = with_columns_at(&values, origin_columns);
        let position = self.output_position(0);
        let at_origin = self.substituted_index(position, &origin);
        let start = self.added(at_origin, first);
        let (element, element_index) =
            self.drain_var(VarName::new("staged_element"), Dim::new(drain.run));
        RunPlace { row, first, values, origin, start, element, element_index }
    }

    /// The copies of the run's accumulators, and of its elements of each
    /// input the output reads at its own position, to registers; those
    /// registers; and the output's value with those loads reading them.
    fn run_inputs(
        &mut self,
        drain: &Drain,
        place: &RunPlace,
    ) -> (Vec<Stmt>, Vec<BufferId>, ValueExpr) {
        let accumulator = self.kernel.buffers[drain.shared].dtype;
        let accumulators =
            self.scratch("staged_acc", accumulator.get(), MemScope::Local, drain.run);
        let tile_start = self.staged_position(drain, place.row, place.first);
        let mut copies = vec![self.vector_copy(
            (accumulators, None),
            (drain.shared, tile_start),
            (drain.run, accumulator),
        )];
        let reduced = ValueExpr::Load { buffer: accumulators, index: place.element_index };
        let output = self.compute.outputs()[0].clone();
        let mut value = self.value(&output.expr, &reduced);
        let mut locals = vec![accumulators];
        for (input, index) in self.contiguous_loads(&value, drain) {
            let dtype = self.kernel.buffers[input].dtype;
            let local = self.scratch("staged_in", dtype.get(), MemScope::Local, drain.run);
            let at_origin = self.substituted_index(index, &place.origin);
            let start = self.added(at_origin, place.first);
            copies.push(self.vector_copy((local, None), (input, start), (drain.run, dtype)));
            value = redirected(&value, (input, index), (local, place.element_index));
            locals.push(local);
        }
        (copies, locals, value)
    }

    /// The run's registers of output elements and the unrolled loop
    /// computing each through `value`, its column loops at the element's.
    fn run_elements(
        &mut self,
        drain: &Drain,
        place: &RunPlace,
        value: &ValueExpr,
    ) -> (BufferId, Stmt) {
        let dtype = self.compute.outputs()[0].dtype;
        let outputs = self.scratch("staged_out", dtype.get(), MemScope::Local, drain.run);
        let column = self.added(place.first, place.element_index);
        let element_columns = self.column_values(drain, column);
        let at_element = with_columns_at(&place.values, element_columns);
        let computed = self.substituted(value, &at_element);
        let store = Stmt::Store { buffer: outputs, index: place.element_index, value: computed };
        let compute = Stmt::For {
            var: place.element,
            extent: Dim::new(drain.run),
            kind: ForKind::Unrolled,
            body: Box::new(store),
        };
        (outputs, compute)
    }

    /// Each column loop's coordinate of the block's tile column `column`,
    /// as the column loops' mixed radix splits it.
    fn column_values(&mut self, drain: &Drain, column: ExprId) -> Vec<(VarId, ExprId)> {
        let extents: Vec<Dim> =
            drain.columns.iter().map(|&id| self.tree.loops()[id].extent).collect();
        let coordinates = self.delinearize(column, &extents);
        drain.columns.iter().map(|&id| VarId::new(id.index())).zip(coordinates).collect()
    }

    /// The output's guards at the run's first element, those reading no
    /// reduction loop, as `store_output` guards each element.
    fn run_guards(&mut self, values: &HashMap<VarId, ExprId>) -> Vec<Condition> {
        let guards: Vec<_> = self
            .tree
            .guards()
            .iter()
            .copied()
            .filter(|guard| !self.reads_reduction(guard))
            .collect();
        let mut conditions = Vec::new();
        for guard in guards {
            let index = self.substituted_index(guard.index, values);
            conditions.push(Condition { index, bound: self.extent(guard.extent) });
        }
        conditions
    }

    /// The loads of global buffers in `value` whose index steps by one along
    /// the run: in the column loops, each loop's term its stride among the
    /// block's columns, as the output's own position's is. A run copies
    /// their elements to registers at once. A load a select's branch makes
    /// may reach outside its tensor where the select takes the other, as a
    /// padded load does, so it stays where it is.
    fn contiguous_loads(&self, value: &ValueExpr, drain: &Drain) -> Vec<(BufferId, ExprId)> {
        let strides = self.column_strides(drain);
        let mut loads: Vec<(BufferId, ExprId)> = unselected_loads(value)
            .into_iter()
            .filter(|&(buffer, index)| {
                self.kernel.buffers[buffer].scope == MemScope::Global
                    && self.steps_with_columns(index, &strides)
            })
            .collect();
        loads.sort_unstable();
        loads.dedup();
        loads
    }

    /// Each column loop's variable and its stride among the block's
    /// columns: the product of the extents inside it.
    fn column_strides(&self, drain: &Drain) -> HashMap<VarId, i64> {
        let mut strides = HashMap::new();
        let mut stride = 1_i64;
        for &id in drain.columns.iter().rev() {
            let _new = strides.insert(VarId::new(id.index()), stride);
            let extent = i64::try_from(self.tree.loops()[id].extent.get()).unwrap_or(i64::MAX);
            stride = stride.saturating_mul(extent);
        }
        strides
    }

    /// Whether `index` reads the column loops only as terms of their
    /// `strides`, so it steps by one with the block's column.
    fn steps_with_columns(&self, index: ExprId, strides: &HashMap<VarId, i64>) -> bool {
        let exprs = &self.kernel.exprs;
        let Some(sum) = LinearSum::of(exprs, index) else { return false };
        let mut seen = 0;
        for (atom, coefficient) in sum.terms() {
            let reads = exprs.vars(atom);
            if !reads.iter().any(|var| strides.contains_key(var)) {
                continue;
            }
            let Expr::Var(var) = exprs.get(atom) else { return false };
            if strides.get(&var) != Some(&coefficient) {
                return false;
            }
            seen += 1;
        }
        seen == strides.len()
    }

    /// `length` elements of `dtype` copied from `source` at its index to
    /// `target` from its index, or from 0 without one, by vector accesses
    /// of up to `VECTOR_BYTES` each: an unrolled loop over the pieces, each
    /// a vectorized loop over `inner`.
    fn vector_copy(
        &mut self,
        (target, target_start): (BufferId, Option<ExprId>),
        (source, source_start): (BufferId, ExprId),
        (length, dtype): (u64, ByteDType),
    ) -> Stmt {
        let element = dtype.element_size().get();
        let piece = (VECTOR_BYTES / element).clamp(1, length);
        let pieces = length / piece;
        let (outer, outer_index) = self.drain_var(VarName::new("staged_piece"), Dim::new(pieces));
        let (inner, inner_index) = self.drain_var(VarName::new("staged_lane"), Dim::new(piece));
        let scaled = self.extent(Dim::new(piece));
        let offset = self.kernel.exprs.mul(outer_index, scaled);
        let offset = self.kernel.exprs.add(offset, inner_index);
        let target_index = match target_start {
            Some(start) => self.added(start, offset),
            None => self.simplify(offset),
        };
        let source_index = self.added(source_start, offset);
        let copy = Stmt::Store {
            buffer: target,
            index: target_index,
            value: ValueExpr::Load { buffer: source, index: source_index },
        };
        let vector = Stmt::For {
            var: inner,
            extent: Dim::new(piece),
            kind: ForKind::Vectorized,
            body: Box::new(copy),
        };
        Stmt::For {
            var: outer,
            extent: Dim::new(pieces),
            kind: ForKind::Unrolled,
            body: Box::new(vector),
        }
    }

    /// The shared tile's position of the chunk's `row` and the block's
    /// `column`.
    fn staged_position(&mut self, drain: &Drain, row: ExprId, column: ExprId) -> ExprId {
        let stride = self.extent(Dim::new(drain.stride));
        let start = self.kernel.exprs.mul(row, stride);
        self.added(start, column)
    }

    /// `loops`' variables as a mixed-radix number, the first outermost.
    fn mixed_radix(&mut self, loops: &[LoopId]) -> ExprId {
        let vars: Vec<ExprId> =
            loops.iter().map(|&id| self.kernel.exprs.var(VarId::new(id.index()))).collect();
        let extents: Vec<Dim> = loops.iter().map(|&id| self.tree.loops()[id].extent).collect();
        self.linearize(&vars, &extents)
    }

    /// `a + b`, simplified.
    fn added(&mut self, a: ExprId, b: ExprId) -> ExprId {
        let sum = self.kernel.exprs.add(a, b);
        self.simplify(sum)
    }

    /// The conditions that `a` equals `b`: `a - b < 1` and `b - a < 1`.
    fn equal(&mut self, a: ExprId, b: ExprId) -> [Condition; 2] {
        let one = self.constant(1);
        let minus_one = self.constant(-1);
        let difference = |this: &mut Self, x: ExprId, y: ExprId| {
            let negated = this.kernel.exprs.mul(y, minus_one);
            let sum = this.kernel.exprs.add(x, negated);
            this.simplify(sum)
        };
        [
            Condition { index: difference(self, a, b), bound: one },
            Condition { index: difference(self, b, a), bound: one },
        ]
    }

    /// A new loop variable over `extent`, and its expression.
    fn drain_var(&mut self, name: VarName, extent: Dim) -> (VarId, ExprId) {
        let var = self.kernel.vars.push(KernelVar::Loop(name));
        if let Some(range) = Interval::of_loop(extent) {
            self.insert_range(var, range);
        }
        (var, self.kernel.exprs.var(var))
    }
}

/// `values` with each column loop at its coordinate of `columns`.
fn with_columns_at(
    values: &HashMap<VarId, ExprId>,
    columns: Vec<(VarId, ExprId)>,
) -> HashMap<VarId, ExprId> {
    let mut values = values.clone();
    values.extend(columns);
    values
}

/// The loads `value` makes outside any select's branches, in order.
fn unselected_loads(value: &ValueExpr) -> Vec<(BufferId, ExprId)> {
    match value {
        ValueExpr::Load { buffer, index } => vec![(*buffer, *index)],
        ValueExpr::Const(_)
        | ValueExpr::Element(_)
        | ValueExpr::Index { .. }
        | ValueExpr::Aligned(_) => Vec::new(),
        ValueExpr::Unary(_, operand)
        | ValueExpr::Cast { value: operand, .. }
        | ValueExpr::Int4 { pair: operand, .. } => unselected_loads(operand),
        ValueExpr::Binary(_, lhs, rhs) => [unselected_loads(lhs), unselected_loads(rhs)].concat(),
        ValueExpr::Select { condition, .. } => unselected_loads(condition),
        ValueExpr::MulAdd { lhs, rhs, addend } => {
            [unselected_loads(lhs), unselected_loads(rhs), unselected_loads(addend)].concat()
        }
    }
}

/// `value` with each load of `from` at `index` reading `to` at its index
/// instead.
fn redirected(
    value: &ValueExpr,
    (from, index): (BufferId, ExprId),
    (to, at): (BufferId, ExprId),
) -> ValueExpr {
    let sub = |operand: &ValueExpr| Box::new(redirected(operand, (from, index), (to, at)));
    match value {
        ValueExpr::Load { buffer, index: read } if *buffer == from && *read == index => {
            ValueExpr::Load { buffer: to, index: at }
        }
        ValueExpr::Load { .. }
        | ValueExpr::Const(_)
        | ValueExpr::Element(_)
        | ValueExpr::Index { .. }
        | ValueExpr::Aligned(_) => value.clone(),
        ValueExpr::Int4 { pair, half } => ValueExpr::Int4 { pair: sub(pair), half: *half },
        ValueExpr::Unary(op, operand) => ValueExpr::Unary(*op, sub(operand)),
        ValueExpr::Binary(op, lhs, rhs) => ValueExpr::Binary(*op, sub(lhs), sub(rhs)),
        ValueExpr::Cast { to: dtype, overflow, value } => {
            ValueExpr::Cast { to: *dtype, overflow: *overflow, value: sub(value) }
        }
        ValueExpr::Select { condition, then, otherwise } => ValueExpr::Select {
            condition: sub(condition),
            then: sub(then),
            otherwise: sub(otherwise),
        },
        ValueExpr::MulAdd { lhs, rhs, addend } => {
            ValueExpr::MulAdd { lhs: sub(lhs), rhs: sub(rhs), addend: sub(addend) }
        }
    }
}
