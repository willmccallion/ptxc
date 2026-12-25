//! `LoopTree`: a compute definition's loop nest as a schedule has shaped it.

use super::error::ScheduleError;
use super::primitive::{RowPadding, StageCount, ThreadAxis};
use super::staged_output::OutputWrite;
use crate::compute::{ComputeDef, IterKind, IterVarId, Scalar, TensorParamId, VarName};
use crate::expr::{Expr, ExprArena, ExprId, Interval, Simplifier, VarId, VarRanges};
use crate::stmt::{Swizzle, WARP_LANES};
use ptxc_core::{ByteDType, Dim, Idx, IndexVec};
use ptxc_target::MmaInstruction;

ptxc_core::define_index!(
    /// A loop a schedule created. Ids are never reused, so a trace replayed
    /// on the same definition makes the same ids.
    pub LoopId
);

/// Whether a loop ranges over output elements or over a reduction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LoopKind {
    /// Made from spatial axes.
    Spatial,
    /// Made from reduction axes.
    Reduce,
}

/// How a loop's iterations run.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LoopAnnotation {
    /// One after another.
    Serial,
    /// Fully unrolled.
    Unrolled,
    /// As one vector operation.
    Vectorized,
    /// In parallel, on a grid or block axis.
    Bound(ThreadAxis),
    /// One after another, the tiles staged at it filled `stages - 1`
    /// iterations ahead.
    Pipelined(StageCount),
}

impl LoopAnnotation {
    /// Whether the loop's iterations run one after another.
    pub const fn runs_serially(self) -> bool {
        matches!(self, Self::Serial | Self::Pipelined(_))
    }

    /// Whether each thread runs the loop's iterations one after another,
    /// as a loop running serially or unrolled does.
    pub const fn runs_in_turn(self) -> bool {
        self.runs_serially() || matches!(self, Self::Unrolled)
    }
}

/// A loop: its name, extent, kind and how it runs.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Loop {
    /// The name it prints with: the axis's, with `.0`, `.1` for split
    /// parts and `_` joining fused names.
    pub name: VarName,
    /// The number of iterations.
    pub extent: Dim,
    /// Spatial or reduction.
    pub kind: LoopKind,
    /// How the iterations run.
    pub annotation: LoopAnnotation,
}

impl Loop {
    /// Whether the loop is a warp's lanes: bound to `threadIdx.x`, which
    /// varies fastest within a warp, over exactly 32.
    pub(crate) fn is_warp_lanes(&self) -> bool {
        self.annotation == LoopAnnotation::Bound(ThreadAxis::ThreadX)
            && self.extent.get() == u64::from(WARP_LANES)
    }
}

/// A condition the loop nest must check: iterations where `index` reaches
/// `extent` fall outside the iteration domain, which a split by a factor
/// that does not divide the extent makes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Guard {
    /// The index, over loop variables.
    pub index: ExprId,
    /// The bound it must stay below.
    pub extent: Dim,
}

/// An input whose tile each iteration of loop `at` reads is staged in shared
/// memory, filled by the block's threads before the loop's body, as TVM's
/// `cache_read` with `compute_at` does.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CacheRead {
    /// The input staged.
    pub tensor: TensorParamId,
    /// The serial loop whose every iteration fills the tile.
    pub at: LoopId,
    /// The compute-level index every load of the input reads.
    pub index: Vec<ExprId>,
    /// The padding every load of the input reads outside it, if they do,
    /// which the tile holds there.
    pub padding: Option<Scalar>,
    /// The type the tile holds: its input's, or that of what each element
    /// is read as (`Primitive::Widen`).
    pub held: ByteDType,
    /// The swizzle the tile's bytes are placed by, if any.
    pub swizzle: Option<Swizzle>,
    /// The unused elements after each row of the tile, if any.
    pub row_padding: Option<RowPadding>,
}

/// An input whose shared tile's elements each thread reads in one
/// iteration of loop `at` are held in its registers
/// (`Primitive::CacheLocal`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LocalCache {
    /// The input, staged in shared memory.
    pub tensor: TensorParamId,
    /// The loop whose every iteration copies them.
    pub at: LoopId,
}

/// An input whose staged tile is a box in the iteration space
/// (`Primitive::Reindex`): a coordinate per group of axes, fused
/// row-major.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Reindexed {
    /// The input.
    pub tensor: TensorParamId,
    /// The groups, outermost first, each its axes outermost first.
    pub groups: Vec<Vec<IterVarId>>,
    /// Each group's coordinate over the nest's loop variables, carried
    /// through each later split and fuse as an axis index is, so a group
    /// fused into one loop stays that loop's index.
    pub coordinates: Vec<ExprId>,
}

ptxc_core::define_index!(
    /// A staged input of a loop tree, numbered in the order it was staged.
    pub(crate) CacheId
);

/// A tile computed by `mma`: the loops it replaces, rows, columns and
/// depth, and the instruction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Tensorized {
    /// The tile's rows, columns and depth.
    pub loops: [LoopId; 3],
    /// The `mma` computing it.
    pub instruction: MmaInstruction,
}

/// The loop nest of one compute definition.
///
/// It holds every loop made so far, the current nest from outermost to
/// innermost, each axis's index over the nest's loop variables, the guards
/// the nest needs, and the inputs staged in shared memory and registers.
#[derive(Clone, Debug)]
pub struct LoopTree {
    pub(super) loops: IndexVec<LoopId, Loop>,
    pub(super) nest: Vec<LoopId>,
    pub(super) exprs: ExprArena,
    pub(super) axes: IndexVec<IterVarId, ExprId>,
    pub(super) guards: Vec<Guard>,
    pub(super) caches: Vec<CacheRead>,
    pub(super) local_caches: Vec<LocalCache>,
    pub(super) reindexed: Vec<Reindexed>,
    pub(super) tensorized: Option<Tensorized>,
    pub(super) output_write: OutputWrite,
}

impl LoopTree {
    /// One serial loop per axis: the spatial axes outermost, then the
    /// reduction axes, each in declaration order.
    pub(crate) fn new(compute: &ComputeDef) -> Self {
        let spatial: Vec<Dim> = compute
            .iter_vars()
            .iter()
            .filter(|iter| iter.kind == IterKind::Spatial)
            .map(|iter| iter.extent)
            .collect();
        Self::over_region(compute, &spatial)
    }

    /// The default nest over a region of `compute`'s domain: its spatial
    /// axes `region` long, in declaration order, each indexing a coordinate
    /// within the region, and its reduction axes whole, as a stage computed
    /// at a loop of its reader covers what one iteration of the loop reads.
    pub(crate) fn over_region(compute: &ComputeDef, region: &[Dim]) -> Self {
        let mut tree = Self {
            loops: IndexVec::new(),
            nest: Vec::new(),
            exprs: ExprArena::new(),
            axes: IndexVec::new(),
            guards: Vec::new(),
            caches: Vec::new(),
            local_caches: Vec::new(),
            reindexed: Vec::new(),
            tensorized: None,
            output_write: OutputWrite::Fragments,
        };
        let mut reductions = Vec::new();
        let mut region = region.iter();
        for iter in compute.iter_vars() {
            let (kind, extent) = match iter.kind {
                IterKind::Spatial => (LoopKind::Spatial, *region.next().unwrap_or(&iter.extent)),
                IterKind::Reduce => (LoopKind::Reduce, iter.extent),
            };
            let id = tree.add_loop(iter.name.clone(), extent, kind);
            let index = tree.var(id);
            let _axis: IterVarId = tree.axes.push(index);
            if kind == LoopKind::Reduce { reductions.push(id) } else { tree.nest.push(id) }
        }
        tree.nest.extend(reductions);
        tree
    }

    /// Every loop made, current or not.
    pub const fn loops(&self) -> &IndexVec<LoopId, Loop> {
        &self.loops
    }

    /// The current nest, outermost first.
    pub fn nest(&self) -> &[LoopId] {
        &self.nest
    }

    /// The arena the axis indices and guards live in; loop `l`'s variable
    /// is `VarId` `l`.
    pub const fn exprs(&self) -> &ExprArena {
        &self.exprs
    }

    /// The index of `axis`, over the nest's loop variables.
    pub fn axis_index(&self, axis: IterVarId) -> ExprId {
        self.axes[axis]
    }

    /// The loop of the nest whose variable is `axis`'s whole index, if one
    /// is: each axis's own loop in the default nest, until a split or fuse
    /// makes its index a combination of loops.
    pub fn loop_of(&self, axis: IterVarId) -> Option<LoopId> {
        let Expr::Var(var) = self.exprs.get(self.axes[axis]) else { return None };
        let id = LoopId::new(var.index());
        self.nest.contains(&id).then_some(id)
    }

    /// The nest's loops `axis`'s index reads, outermost first.
    pub(crate) fn loops_over(&self, axis: IterVarId) -> Vec<LoopId> {
        let vars = self.exprs.vars(self.axes[axis]);
        self.nest.iter().copied().filter(|&id| vars.contains(&Self::var_of(id))).collect()
    }

    /// The guards the nest must check.
    pub fn guards(&self) -> &[Guard] {
        &self.guards
    }

    /// The tile `mma` computes, if the nest is tensorized.
    pub const fn tensorized(&self) -> Option<Tensorized> {
        self.tensorized
    }

    /// The inputs staged in shared memory, in the order they were staged.
    pub fn caches(&self) -> &[CacheRead] {
        &self.caches
    }

    /// The inputs held in registers, in the order they were cached.
    pub fn local_caches(&self) -> &[LocalCache] {
        &self.local_caches
    }

    /// The inputs whose tiles are boxes in the iteration space, in the
    /// order they were reindexed.
    pub fn reindexed(&self) -> &[Reindexed] {
        &self.reindexed
    }

    /// Each current loop's variable ranges over `[0, extent)`.
    pub fn ranges(&self) -> VarRanges {
        let mut ranges = VarRanges::new();
        for &id in &self.nest {
            if let Some(range) = Interval::of_loop(self.loops[id].extent) {
                ranges.insert(Self::var_of(id), range);
            }
        }
        ranges
    }

    pub(super) fn var_of(id: LoopId) -> VarId {
        VarId::new(id.index())
    }

    pub(super) fn var(&mut self, id: LoopId) -> ExprId {
        self.exprs.var(Self::var_of(id))
    }

    pub(super) fn add_loop(&mut self, name: VarName, extent: Dim, kind: LoopKind) -> LoopId {
        self.loops.push(Loop { name, extent, kind, annotation: LoopAnnotation::Serial })
    }

    /// The loop `id`, which must be in the nest and still serial.
    pub(super) fn serial_loop(&self, id: LoopId) -> Result<&Loop, ScheduleError> {
        let current = self.current_loop(id)?;
        if current.annotation == LoopAnnotation::Serial {
            Ok(current)
        } else {
            Err(ScheduleError::Annotated(current.name.clone()))
        }
    }

    /// The loop `id`, which must be in the nest.
    pub(super) fn current_loop(&self, id: LoopId) -> Result<&Loop, ScheduleError> {
        let found = self.loops.get(id).ok_or(ScheduleError::UnknownLoop(id))?;
        if self.nest.contains(&id) {
            Ok(found)
        } else {
            Err(ScheduleError::NotInNest(found.name.clone()))
        }
    }

    /// The position of `id` in the nest, which it must be in.
    pub(super) fn position(&self, id: LoopId) -> Result<usize, ScheduleError> {
        let found = self.loops.get(id).ok_or(ScheduleError::UnknownLoop(id))?;
        self.nest
            .iter()
            .position(|&nested| nested == id)
            .ok_or_else(|| ScheduleError::NotInNest(found.name.clone()))
    }

    /// `id` simplified over the current loops' ranges.
    pub(super) fn simplified(&mut self, id: ExprId) -> ExprId {
        let ranges = self.ranges();
        Simplifier::new(&ranges).simplify(&mut self.exprs, id)
    }

    /// Replaces `old`'s variable by `value` in every axis index, guard and
    /// reindexed coordinate, after `old` has left the nest, then simplifies
    /// them over the new loops' ranges. Substitution keeps the values an
    /// index takes, so a guard stays exactly as necessary as it was.
    pub(super) fn replace_var(&mut self, old: LoopId, value: ExprId) {
        let ranges = self.ranges();
        let mut simplifier = Simplifier::new(&ranges);
        let var = Self::var_of(old);
        let mut replace = |exprs: &mut ExprArena, id: &mut ExprId| {
            let substituted = exprs.substitute(*id, var, value);
            *id = simplifier.simplify(exprs, substituted);
        };
        for axis in self.axes.ids() {
            replace(&mut self.exprs, &mut self.axes[axis]);
        }
        for guard in &mut self.guards {
            replace(&mut self.exprs, &mut guard.index);
        }
        let coordinates = self.reindexed.iter_mut().flat_map(|found| &mut found.coordinates);
        for coordinate in coordinates {
            replace(&mut self.exprs, coordinate);
        }
    }
}
