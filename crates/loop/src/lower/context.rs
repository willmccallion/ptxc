//! The lowering context: the kernel being built, and how compute-level
//! indices, loads and values become kernel-level ones.

use super::cache::{Tile, allocate_tiles};
use super::local::LocalTile;
use super::parts::KernelParts;
use super::source::{InputSource, Placement};
use crate::compute::{
    ComputeDef, IndexVar, IterKind, IterVarId, TensorExpr, TensorParamId, VarName,
};
use crate::expr::{Expr, ExprId, Interval, Simplifier, VarId};
use crate::schedule::{
    CacheId, Guard, LoopAnnotation, LoopId, LoopKind, LoopTree, ThreadAxis, WARP_LANES,
};
use crate::stmt::{Access, BufferId, Condition, ForKind, KernelVar, MemScope, Stmt, ValueExpr};
use ptxc_core::{DType, Dim, Idx, IndexVec, Layout, Rank};
use std::collections::{BTreeSet, HashMap};

/// Whether gather-index collection descends into a reduction's body.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReductionBodies {
    Include,
    Skip,
}

/// One stage's lowering into the kernel `kernel` is building: the stage's
/// definition and loops, and where its tensors and staged tiles are.
pub(super) struct Lowerer<'s, 'k> {
    pub(super) kernel: &'k mut KernelParts,
    pub(super) compute: &'s ComputeDef,
    pub(super) tree: &'s LoopTree,
    inputs: IndexVec<TensorParamId, InputSource>,
    pub(super) outputs: Vec<BufferId>,
    placement: Placement,
    loaded: HashMap<VarId, VarId>,
    /// The tiles of the inputs staged in shared memory, by stage.
    pub(super) tiles: IndexVec<CacheId, Tile>,
    /// The inputs held in registers.
    pub(super) locals: Vec<LocalTile>,
    /// A tensorized nest's lane, its index on `threadIdx.x`.
    pub(super) lane: Option<VarId>,
    /// The chain's stages computed at each loop, which each iteration runs
    /// before its body.
    pub(super) stages_at: HashMap<LoopId, Vec<Stmt>>,
    /// For a loop whose iterations do not all read the tiles staged at it,
    /// the condition over its variable under which one does: the others'
    /// fills are skipped.
    pub(super) fill_guards: HashMap<LoopId, Condition>,
}

/// What one stage of a kernel reads and writes: the buffer of each of its
/// inputs, of each of its outputs, and where its points sit.
pub(super) struct StageBuffers {
    pub(super) inputs: IndexVec<TensorParamId, InputSource>,
    pub(super) outputs: Vec<BufferId>,
    pub(super) placement: Placement,
}

impl StageBuffers {
    /// No buffers yet, for the kernel's own stage.
    const fn none() -> Self {
        Self { inputs: IndexVec::new(), outputs: Vec::new(), placement: Placement::Root }
    }
}

impl<'s, 'k> Lowerer<'s, 'k> {
    /// The lowerer of a kernel of one stage, `compute` over `tree`, its
    /// inputs and outputs the kernel's parameters.
    pub(super) fn new(
        kernel: &'k mut KernelParts,
        compute: &'s ComputeDef,
        tree: &'s LoopTree,
    ) -> Self {
        let mut lowerer = Self::wired(kernel, compute, tree, StageBuffers::none());
        lowerer.add_params();
        lowerer
    }

    /// A lowerer of `compute` over `tree` that measures boxes of its
    /// indices and loads nothing, so it adds no parameters.
    pub(super) fn measuring(
        kernel: &'k mut KernelParts,
        compute: &'s ComputeDef,
        tree: &'s LoopTree,
    ) -> Self {
        Self::wired(kernel, compute, tree, StageBuffers::none())
    }

    /// The lowerer of one stage of `kernel`, `compute` over `tree`, reading
    /// and writing `buffers`.
    pub(super) fn wired(
        kernel: &'k mut KernelParts,
        compute: &'s ComputeDef,
        tree: &'s LoopTree,
        buffers: StageBuffers,
    ) -> Self {
        let lane = tree.tensorized().map(|_| {
            let name = VarName::new("lane");
            let lane = kernel.vars.push(KernelVar::Thread { name, axis: ThreadAxis::ThreadX });
            if let Some(range) = Interval::of_loop(Dim::new(WARP_LANES)) {
                kernel.ranges.insert(lane, range);
            }
            lane
        });
        Self {
            kernel,
            compute,
            tree,
            inputs: buffers.inputs,
            outputs: buffers.outputs,
            placement: buffers.placement,
            loaded: HashMap::new(),
            tiles: IndexVec::new(),
            locals: Vec::new(),
            lane,
            stages_at: HashMap::new(),
            fill_guards: HashMap::new(),
        }
    }

    fn add_params(&mut self) {
        for param in self.compute.inputs() {
            let buffer =
                self.kernel.global(param.name.clone(), param.dtype, &param.shape, Access::Read);
            let _input: TensorParamId = self.inputs.push(InputSource::Global(buffer));
        }
        for output in self.compute.outputs() {
            let shape = self.compute.stored_shape(output);
            let buffer =
                self.kernel.global(output.name.clone(), output.dtype.get(), shape, Access::Write);
            self.outputs.push(buffer);
        }
    }

    /// A new shared or local buffer.
    pub(super) fn scratch(
        &mut self,
        name: &str,
        dtype: DType,
        scope: MemScope,
        size: u64,
    ) -> BufferId {
        self.kernel.scratch(name, dtype, scope, size)
    }

    /// `tensor`'s global buffer.
    pub(super) fn input_buffer(&self, tensor: TensorParamId) -> BufferId {
        self.inputs[tensor].buffer()
    }

    /// Adds `var`'s range, for simplifying expressions that read it.
    pub(super) fn insert_range(&mut self, var: VarId, range: Interval) {
        self.kernel.ranges.insert(var, range);
    }

    /// What `build` makes with `var`, a variable with a range, in `range`
    /// instead, as a condition around what it makes keeps it; `var`'s range
    /// restored after.
    pub(super) fn with_range<T>(
        &mut self,
        var: VarId,
        range: Interval,
        build: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let Some(outer) = self.kernel.ranges.get(var) else { return build(self) };
        self.kernel.ranges.insert(var, range);
        let built = build(self);
        self.kernel.ranges.insert(var, outer);
        built
    }

    /// Bounds of `id`'s value over the variables' ranges, if they have them.
    pub(super) fn bounds(&self, id: ExprId) -> Option<Interval> {
        self.kernel.exprs.bounds(id, &self.kernel.ranges)
    }

    /// `expr`, a constant, in the kernel arena.
    pub(super) fn constant(&mut self, value: i64) -> ExprId {
        self.kernel.exprs.constant(value)
    }

    /// `id` simplified over the loops' ranges.
    pub(super) fn simplify(&mut self, id: ExprId) -> ExprId {
        Simplifier::new(&self.kernel.ranges).simplify(&mut self.kernel.exprs, id)
    }

    /// The kernel expression for compute index expression `id`: axes become
    /// their indices over the loops, and loaded indices kernel variables.
    pub(super) fn translate(&mut self, id: ExprId) -> ExprId {
        self.translate_with(id, &HashMap::new())
    }

    /// `id` translated with the axes `axes` holds at the values it gives
    /// them instead.
    pub(super) fn translate_with(
        &mut self,
        id: ExprId,
        axes: &HashMap<IterVarId, ExprId>,
    ) -> ExprId {
        let pair =
            |this: &mut Self, a, b| (this.translate_with(a, axes), this.translate_with(b, axes));
        match self.compute.exprs().get(id) {
            Expr::Var(var) => match &self.compute.vars()[var] {
                IndexVar::Iter(axis) => {
                    axes.get(axis).copied().unwrap_or_else(|| self.axis_value(*axis))
                }
                IndexVar::Loaded { .. } => {
                    let kernel_var = self.loaded_var(var);
                    self.kernel.exprs.var(kernel_var)
                }
            },
            Expr::Const(value) => self.kernel.exprs.constant(value),
            Expr::Add(a, b) => {
                let (a, b) = pair(self, a, b);
                self.kernel.exprs.add(a, b)
            }
            Expr::Mul(a, b) => {
                let (a, b) = pair(self, a, b);
                self.kernel.exprs.mul(a, b)
            }
            Expr::FloorDiv(a, b) => {
                let (a, b) = pair(self, a, b);
                self.kernel.exprs.floor_div(a, b)
            }
            Expr::FloorMod(a, b) => {
                let (a, b) = pair(self, a, b);
                self.kernel.exprs.floor_mod(a, b)
            }
            Expr::Min(a, b) => {
                let (a, b) = pair(self, a, b);
                self.kernel.exprs.min(a, b)
            }
            Expr::Max(a, b) => {
                let (a, b) = pair(self, a, b);
                self.kernel.exprs.max(a, b)
            }
        }
    }

    /// The value of `axis` at the current point: its index over the loops,
    /// from its region's origin where the stage is computed in one.
    fn axis_value(&mut self, axis: IterVarId) -> ExprId {
        let index = self.tree.axis_index(axis);
        match &self.placement {
            Placement::Attached { origins, .. } => match origins.get(&axis) {
                Some(&origin) => self.kernel.exprs.add(origin, index),
                None => index,
            },
            Placement::Root => index,
        }
    }

    /// The kernel variable for compute gather index `var`, made once.
    fn loaded_var(&mut self, var: VarId) -> VarId {
        if let Some(&kernel_var) = self.loaded.get(&var) {
            return kernel_var;
        }
        let kernel_var =
            self.kernel.vars.push(KernelVar::Loaded(self.compute.var_name(var).clone()));
        let _new: Option<VarId> = self.loaded.insert(var, kernel_var);
        kernel_var
    }

    /// `dim` as an index constant. It fits: `ComputeBuilder::finish`
    /// rejects extents and tensor sizes past `i64::MAX`.
    pub(super) fn extent(&mut self, dim: Dim) -> ExprId {
        self.kernel.exprs.constant(i64::try_from(dim.get()).unwrap_or(i64::MAX))
    }

    /// The row-major flat position of `indices` in `dims`, simplified.
    pub(super) fn linearize(&mut self, indices: &[ExprId], dims: &[Dim]) -> ExprId {
        let mut flat = self.constant(0);
        for (&index, &dim) in indices.iter().zip(dims) {
            let extent = self.extent(dim);
            let scaled = self.kernel.exprs.mul(flat, extent);
            flat = self.kernel.exprs.add(scaled, index);
        }
        self.simplify(flat)
    }

    /// The row-major coordinates in `dims` of flat position `flat`, each
    /// `floormod(floordiv(flat, inner), dim)` for the product `inner` of
    /// the dims inside it, as `fuse` recovers its loops.
    pub(super) fn delinearize(&mut self, flat: ExprId, dims: &[Dim]) -> Vec<ExprId> {
        let mut inner: Vec<u64> = dims
            .iter()
            .rev()
            .scan(1_u64, |product, dim| {
                let inside = *product;
                *product = product.saturating_mul(dim.get());
                Some(inside)
            })
            .collect();
        inner.reverse();
        let mut coordinates = Vec::new();
        for (&dim, inside) in dims.iter().zip(inner) {
            let (divisor, modulus) = (self.extent(Dim::new(inside)), self.extent(dim));
            let quotient = self.kernel.exprs.floor_div(flat, divisor);
            coordinates.push(self.kernel.exprs.floor_mod(quotient, modulus));
        }
        coordinates
    }

    /// The flat position, in a global tensor of `dims` stored in `layout`,
    /// of the element at `indices`: the indices taken in the layout's
    /// memory order, row-major.
    pub(super) fn global_position(
        &mut self,
        indices: &[ExprId],
        dims: &[Dim],
        layout: Layout,
    ) -> ExprId {
        let order = layout.memory_order(Rank::new(dims.len()));
        let (indices, dims): (Vec<ExprId>, Vec<Dim>) =
            order.iter().map(|axis| (indices[axis.index()], dims[axis.index()])).unzip();
        self.linearize(&indices, &dims)
    }

    /// The flat position in `tensor` of the compute-level `index`.
    fn input_position(&mut self, tensor: TensorParamId, index: &[ExprId]) -> ExprId {
        let translated: Vec<ExprId> = index.iter().map(|&id| self.translate(id)).collect();
        if let InputSource::Region { region, .. } = &self.inputs[tensor] {
            let region = region.clone();
            return self.region_position(&region, &translated);
        }
        let param = &self.compute.inputs()[tensor];
        let (dims, layout) = (param.shape.dims().to_vec(), param.layout);
        self.global_position(&translated, &dims, layout)
    }

    /// The current spatial point: each spatial axis's index over the loops.
    pub(super) fn spatial_point(&self) -> Vec<ExprId> {
        self.compute
            .iter_vars()
            .iter_enumerated()
            .filter(|(_, iter)| iter.kind == IterKind::Spatial)
            .map(|(axis, _)| self.tree.axis_index(axis))
            .collect()
    }

    /// The flat position of the current spatial point in output `output`,
    /// one with no destination.
    pub(super) fn output_position(&mut self, output: usize) -> ExprId {
        let indices = self.spatial_point();
        if let Placement::Attached { region, .. } = &self.placement {
            let extents = region.extents.clone();
            return self.linearize(&indices, &extents);
        }
        let dims = self.compute.output_shape().dims().to_vec();
        let layout = self.compute.outputs()[output].layout;
        self.global_position(&indices, &dims, layout)
    }

    /// `expr` as a kernel value. `reduced` stands in for the definition's
    /// one reduction node where `expr` holds it; a reduction's body and an
    /// elementwise output hold none (D40), so there it is never read.
    pub(super) fn value(&mut self, expr: &TensorExpr, reduced: &ValueExpr) -> ValueExpr {
        let sub = |this: &mut Self, operand: &TensorExpr| Box::new(this.value(operand, reduced));
        match expr {
            TensorExpr::Load { tensor, index, padding } => {
                if let Some(tile) = self.tile_load(*tensor) {
                    return tile;
                }
                if let Some(padding) = padding {
                    return self.padded_load(*tensor, index, *padding);
                }
                let index = self.input_position(*tensor, index);
                ValueExpr::Load { buffer: self.inputs[*tensor].buffer(), index }
            }
            TensorExpr::Const(scalar) => ValueExpr::Const(*scalar),
            TensorExpr::Index { index, dtype } => {
                ValueExpr::Index { index: self.translate(*index), dtype: *dtype }
            }
            TensorExpr::Unary(op, operand) => ValueExpr::Unary(*op, sub(self, operand)),
            TensorExpr::Binary(op, lhs, rhs) => {
                ValueExpr::Binary(*op, sub(self, lhs), sub(self, rhs))
            }
            TensorExpr::Cast { to, value, .. } if self.is_held_as(value, *to) => {
                self.value(value, reduced)
            }
            TensorExpr::Cast { to, overflow, value } => {
                ValueExpr::Cast { to: *to, overflow: *overflow, value: sub(self, value) }
            }
            TensorExpr::Select { condition, then, otherwise } => ValueExpr::Select {
                condition: sub(self, condition),
                then: sub(self, then),
                otherwise: sub(self, otherwise),
            },
            TensorExpr::Reduce { .. }
            | TensorExpr::ArgReduce { .. }
            | TensorExpr::SoftmaxSum { .. } => reduced.clone(),
        }
    }

    /// Whether `read` loads an input whose staged tile holds its elements as
    /// `to`, so a cast to it changes nothing.
    fn is_held_as(&self, read: &TensorExpr, to: DType) -> bool {
        let TensorExpr::Load { tensor, .. } = read else { return false };
        self.held_dtype(*tensor).is_some_and(|held| held.get() == to)
    }

    /// `body` inside the loops of `loops`, outermost first, each loop that
    /// a tile is staged or an input held in registers at filling it first.
    pub(super) fn wrap_loops(&mut self, loops: &[LoopId], body: Stmt) -> Stmt {
        loops.iter().rev().fold(body, |body, &id| {
            let found = &self.tree.loops()[id];
            let (var, extent) = (VarId::new(id.index()), found.extent);
            let kind = for_kind(found.annotation);
            let body = match self.stages_at.remove(&id) {
                // The barrier first keeps the last iteration's readers of
                // the stages' regions ahead of this one's writers.
                Some(stages) => Stmt::Seq(vec![Stmt::Barrier, after_stages(stages, body)]),
                None => body,
            };
            let locals = self.locals_read_in(id, &body);
            let body = self.copy_locals_before(&locals, body);
            let tiles = self.tiles_read_in(id, &body);
            let looped = match found.annotation {
                LoopAnnotation::Pipelined(stages) if !tiles.is_empty() => {
                    self.pipelined((var, extent), stages, &tiles, body)
                }
                _ => {
                    let body = self.fill_before(&tiles, var, body);
                    Stmt::For { var, extent, kind, body: Box::new(body) }
                }
            };
            let looped = allocate_tiles(&tiles, looped);
            locals.iter().rev().fold(looped, |body, local| Stmt::Alloc {
                buffer: local.buffer,
                body: Box::new(body),
            })
        })
    }

    /// `body` inside an `If` per guard.
    pub(super) fn wrap_guards<'g>(
        &mut self,
        guards: impl IntoIterator<Item = &'g Guard>,
        body: Stmt,
    ) -> Stmt {
        let guards: Vec<Guard> = guards.into_iter().copied().collect();
        guards.iter().rev().fold(body, |body, guard| {
            let bound = self.extent(guard.extent);
            let condition = Condition { index: guard.index, bound };
            Stmt::If { condition, then: Box::new(body), otherwise: None }
        })
    }

    /// `body` inside a `LoadIndex` for every gather index `expr` reads,
    /// directly or through another gather index, earliest first.
    pub(super) fn wrap_loaded(&mut self, expr: &TensorExpr, body: Stmt) -> Stmt {
        self.wrap_loaded_in(expr, ReductionBodies::Include, body)
    }

    /// As `wrap_loaded`, but only for the indices read outside the
    /// reduction's body, which is all that is bound after the reduction.
    pub(super) fn wrap_loaded_outside_reduction(&mut self, expr: &TensorExpr, body: Stmt) -> Stmt {
        self.wrap_loaded_in(expr, ReductionBodies::Skip, body)
    }

    /// As `wrap_loaded`, for the indices `index` reads.
    pub(super) fn wrap_index_loads(&mut self, index: ExprId, body: Stmt) -> Stmt {
        let mut used = BTreeSet::new();
        self.collect_index_loads(index, &mut used);
        self.bind_loaded(used, body)
    }

    fn wrap_loaded_in(&mut self, expr: &TensorExpr, bodies: ReductionBodies, body: Stmt) -> Stmt {
        let mut used = BTreeSet::new();
        self.collect_loaded(expr, bodies, &mut used);
        self.bind_loaded(used, body)
    }

    /// `body` inside a `LoadIndex` for each of `used`, earliest first.
    fn bind_loaded(&mut self, used: BTreeSet<VarId>, body: Stmt) -> Stmt {
        used.into_iter().rev().fold(body, |body, var| {
            let IndexVar::Loaded { tensor, index, .. } = self.compute.vars()[var].clone() else {
                return body;
            };
            let kernel_var = self.loaded_var(var);
            let position = self.input_position(tensor, &index);
            Stmt::LoadIndex {
                var: kernel_var,
                buffer: self.inputs[tensor].buffer(),
                index: position,
                body: Box::new(body),
            }
        })
    }

    fn collect_loaded(
        &self,
        expr: &TensorExpr,
        bodies: ReductionBodies,
        used: &mut BTreeSet<VarId>,
    ) {
        match expr {
            TensorExpr::Load { index, .. } => {
                for &id in index {
                    self.collect_index_loads(id, used);
                }
            }
            TensorExpr::Const(_) => {}
            TensorExpr::Index { index, .. } => self.collect_index_loads(*index, used),
            TensorExpr::Unary(_, value) | TensorExpr::Cast { value, .. } => {
                self.collect_loaded(value, bodies, used);
            }
            TensorExpr::Reduce { .. }
            | TensorExpr::ArgReduce { .. }
            | TensorExpr::SoftmaxSum { .. } => {
                if bodies == ReductionBodies::Include {
                    for operand in expr.operands() {
                        self.collect_loaded(operand, bodies, used);
                    }
                }
            }
            TensorExpr::Binary(_, lhs, rhs) => {
                self.collect_loaded(lhs, bodies, used);
                self.collect_loaded(rhs, bodies, used);
            }
            TensorExpr::Select { condition, then, otherwise } => {
                self.collect_loaded(condition, bodies, used);
                self.collect_loaded(then, bodies, used);
                self.collect_loaded(otherwise, bodies, used);
            }
        }
    }

    fn collect_index_loads(&self, id: ExprId, used: &mut BTreeSet<VarId>) {
        for var in self.compute.exprs().vars(id) {
            if let IndexVar::Loaded { index, .. } = &self.compute.vars()[var]
                && used.insert(var)
            {
                for &inner in index {
                    self.collect_index_loads(inner, used);
                }
            }
        }
    }

    /// The loops of the nest that no axis binds, outermost first.
    pub(super) fn serial_loops(&self) -> Vec<LoopId> {
        self.tree
            .nest()
            .iter()
            .copied()
            .filter(|&id| !matches!(self.tree.loops()[id].annotation, LoopAnnotation::Bound(_)))
            .collect()
    }

    /// Whether `stmt` reads any of the kernel's inputs.
    pub(super) fn reads_input(&self, stmt: &Stmt) -> bool {
        self.inputs.iter().any(|source| stmt.reads(source.buffer()))
    }

    /// Whether a guard reads a reduction loop.
    pub(super) fn reads_reduction(&self, guard: &Guard) -> bool {
        self.tree
            .exprs()
            .vars(guard.index)
            .iter()
            .any(|var| self.tree.loops()[LoopId::new(var.index())].kind == LoopKind::Reduce)
    }
}

/// `body` after `stages`, each followed by a barrier, so what it stores
/// is visible to every thread of the block before the next reads it.
pub(super) fn after_stages(stages: Vec<Stmt>, body: Stmt) -> Stmt {
    let mut steps = Vec::new();
    for stage in stages {
        steps.extend([stage, Stmt::Barrier]);
    }
    steps.push(body);
    Stmt::Seq(steps)
}

/// How a loop with `annotation` runs once lowered.
pub(super) const fn for_kind(annotation: LoopAnnotation) -> ForKind {
    match annotation {
        LoopAnnotation::Unrolled => ForKind::Unrolled,
        LoopAnnotation::Vectorized => ForKind::Vectorized,
        LoopAnnotation::Serial | LoopAnnotation::Bound(_) | LoopAnnotation::Pipelined(_) => {
            ForKind::Serial
        }
    }
}
