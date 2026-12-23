//! `Primitive::StageOutput`: a tensorized product's output written through
//! shared memory, as CUTLASS's epilogue writes it (D151). The warps store
//! their accumulators to a shared tile one chunk of rows at a time; the
//! block's threads then take runs of adjacent output elements from it,
//! each computed through the output's expression and stored at once, so a
//! warp's stores and its reads of inputs at the output's own position are
//! adjacent rather than spread over a fragment's rows.

use super::error::ScheduleError;
use super::loop_tree::{CacheId, LoopAnnotation, LoopId, LoopKind, LoopTree};
use crate::compute::{ComputeDef, IndexVar, IterKind, IterVarId};
use crate::expr::{Expr, LinearSum};
use ptxc_core::{ByteSize, Dim, Rank};

/// The bytes a thread stores at once: `st.global.v4.b32`.
const RUN_BYTES: u64 = 16;

/// The words after each row of the shared tile, so the rows of one
/// fragment store, 32 words apart when the tile's columns are a multiple
/// of 32 words, start in different banks.
pub(crate) const ROW_PADDING_WORDS: u64 = 4;

/// The bytes an accumulator holds: `i32` or `f32`.
const ACCUMULATOR_BYTES: u64 = 4;

/// How a tensorized product's output leaves its fragments.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum OutputWrite {
    /// Each lane stores its fragments' elements where they belong.
    #[default]
    Fragments,
    /// Through a shared tile in runs of adjacent elements
    /// (`Primitive::StageOutput`).
    StagedRuns,
}

/// Why a tensorized product's output cannot be staged.
#[derive(Clone, Copy, PartialEq, Eq, Debug, thiserror::Error)]
pub enum StagingError {
    /// The nest is not tensorized.
    #[error("the nest is not tensorized")]
    Untensorized,
    /// The nest is a tensorized softmax sum, whose output its warps store
    /// row by row.
    #[error("a softmax sum's output is not staged")]
    Softmax,
    /// The output's expression gathers, so its loads need their indices
    /// loaded per element.
    #[error("the output's expression reads gathered indices")]
    Gathers,
    /// The output's innermost stored axis is not the tile's columns, or
    /// the block's column loops do not cover adjacent columns.
    #[error("the tile's columns are not the output's adjacent elements")]
    Columns,
    /// A run does not divide the tile's or the output's columns.
    #[error("runs of {run:?} elements do not divide the columns")]
    Run {
        /// The elements of a run.
        run: Dim,
    },
}

/// The block-tile loops a staged output's drain walks.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct StagedTile {
    /// The loops over the block's columns, innermost first: each one's
    /// stride in the output is the product of the extents before it.
    pub(crate) columns: Vec<LoopId>,
    /// The loops over one chunk's rows, outermost first.
    pub(crate) rows: Vec<LoopId>,
    /// The loops each chunk is one point of, outermost first.
    pub(crate) chunks: Vec<LoopId>,
    /// The adjacent elements a thread stores at once.
    pub(crate) run: Dim,
    /// The staged input whose tile's bytes the shared tile reuses, once
    /// the reduction is done with them, if it fits there.
    pub(crate) reuses: Option<CacheId>,
}

impl StagedTile {
    /// The columns of the block's tile.
    pub(crate) fn column_count(&self, tree: &LoopTree) -> u64 {
        extents(tree, &self.columns)
    }

    /// The rows of one chunk.
    pub(crate) fn row_count(&self, tree: &LoopTree) -> u64 {
        extents(tree, &self.rows)
    }

    /// The bytes of the shared tile holding one chunk's accumulators.
    pub(crate) fn shared_bytes(&self, tree: &LoopTree) -> ByteSize {
        let row = self.column_count(tree) + ROW_PADDING_WORDS;
        ByteSize::new(self.row_count(tree) * row * ACCUMULATOR_BYTES)
    }
}

/// The product of `loops`' extents.
fn extents(tree: &LoopTree, loops: &[LoopId]) -> u64 {
    loops.iter().map(|&id| tree.loops()[id].extent.get()).product()
}

impl LoopTree {
    /// Writes the tensorized output through shared memory
    /// (`Primitive::StageOutput`); validation checks it can.
    pub(crate) fn stage_output(&mut self) -> Result<(), ScheduleError> {
        if self.tensorized.is_none() {
            return Err(ScheduleError::Staging(StagingError::Untensorized));
        }
        if self.output_write == OutputWrite::StagedRuns {
            return Err(ScheduleError::AlreadyStagedOutput);
        }
        self.output_write = OutputWrite::StagedRuns;
        Ok(())
    }

    /// How the output is written.
    pub const fn output_write(&self) -> OutputWrite {
        self.output_write
    }
}

/// Where a staged output's shared tile may live: in the bytes of `host`,
/// a staged input's tile and its size, or in `budget` more bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedRoom {
    pub(crate) host: Option<(CacheId, ByteSize)>,
    pub(crate) budget: ByteSize,
}

/// The tile `compute`'s tensorized output is drained over in `tree`, each
/// chunk as many rows as fit `room`, in a staged input's bytes where they
/// fit there: all the block's rows of one row of `mma` tiles, or one
/// warp's.
pub(crate) fn staged_tile(
    compute: &ComputeDef,
    tree: &LoopTree,
    room: SharedRoom,
) -> Result<StagedTile, StagingError> {
    let tile = tree.tensorized().ok_or(StagingError::Untensorized)?;
    if gathers(compute) {
        return Err(StagingError::Gathers);
    }
    let [m, n, _] = tile.loops;
    let column_axis = innermost_stored_axis(compute).ok_or(StagingError::Columns)?;
    let inside = block_loops(tree);
    let column_vars = tree.exprs().vars(tree.axis_index(column_axis));
    let (columns, rows): (Vec<LoopId>, Vec<LoopId>) =
        inside.iter().partition(|&&id| column_vars.contains(&LoopTree::var_of(id)));
    let columns = adjacent_columns(tree, column_axis, &columns).ok_or(StagingError::Columns)?;
    if !columns.contains(&n) {
        return Err(StagingError::Columns);
    }
    let run = run_length(compute)?;
    let column_count = extents(tree, &columns);
    let axis_extent = compute.iter_vars()[column_axis].extent.get();
    if !column_count.is_multiple_of(run.get()) || !axis_extent.is_multiple_of(run.get()) {
        return Err(StagingError::Run { run });
    }
    let warps: Vec<LoopId> =
        rows.iter().copied().filter(|&id| tree.loops()[id].annotation.is_thread()).collect();
    let tiles: Vec<LoopId> =
        rows.iter().copied().filter(|&id| id != m && !warps.contains(&id)).collect();
    let whole_rows = StagedTile {
        columns: columns.clone(),
        rows: [&warps[..], &[m]].concat(),
        chunks: tiles.clone(),
        run,
        reuses: None,
    };
    let warp_rows = StagedTile {
        columns,
        rows: vec![m],
        chunks: [&tiles[..], &warps[..]].concat(),
        run,
        reuses: None,
    };
    Ok(placed(whole_rows, tree, room).unwrap_or_else(|| placed_anyway(warp_rows, tree, room)))
}

/// `tile` in its host's bytes where it fits there, else in the budget,
/// if it fits that.
fn placed(tile: StagedTile, tree: &LoopTree, room: SharedRoom) -> Option<StagedTile> {
    let bytes = tile.shared_bytes(tree);
    match room.host {
        Some((cache, host)) if bytes <= host => Some(StagedTile { reuses: Some(cache), ..tile }),
        _ => (bytes <= room.budget).then_some(tile),
    }
}

/// `tile` placed as `placed` places it, or in bytes of its own, which
/// validation then finds too many.
fn placed_anyway(tile: StagedTile, tree: &LoopTree, room: SharedRoom) -> StagedTile {
    placed(tile.clone(), tree, room).unwrap_or(tile)
}

/// Whether the output's expression reads an index loaded from memory.
fn gathers(compute: &ComputeDef) -> bool {
    let indices = compute.outputs().iter().flat_map(|output| output.expr.indices());
    let mut vars = indices.flat_map(|index| compute.exprs().vars(index));
    vars.any(|var| matches!(compute.vars()[var], IndexVar::Loaded { .. }))
}

/// The spatial axis the first output stores innermost, if it has one.
fn innermost_stored_axis(compute: &ComputeDef) -> Option<IterVarId> {
    let output = compute.outputs().first()?;
    let rank = Rank::new(compute.output_shape().dims().len());
    let position = output.layout.memory_order(rank).last()?.index();
    let mut spatial = compute
        .iter_vars()
        .iter_enumerated()
        .filter(|(_, iter)| iter.kind == IterKind::Spatial)
        .map(|(axis, _)| axis);
    spatial.nth(position)
}

/// The nest's loops inside its block: those bound to a thread axis and
/// the spatial loops inside its first reduction loop, which a tensorized
/// nest keeps for the warps' tiles and the `mma`'s rows and columns.
fn block_loops(tree: &LoopTree) -> Vec<LoopId> {
    let nest = tree.nest();
    let first_reduction =
        nest.iter().position(|&id| tree.loops()[id].kind == LoopKind::Reduce).unwrap_or(nest.len());
    let threads = nest.iter().copied().filter(|&id| tree.loops()[id].annotation.is_thread());
    let tiles = nest[first_reduction..]
        .iter()
        .copied()
        .filter(|&id| tree.loops()[id].kind == LoopKind::Spatial);
    threads.chain(tiles).collect()
}

/// `columns`, innermost first, if they index `axis` as a mixed radix from
/// one: the smallest stride 1, each next the extents below it, so the
/// block's columns are adjacent elements of the axis.
fn adjacent_columns(tree: &LoopTree, axis: IterVarId, columns: &[LoopId]) -> Option<Vec<LoopId>> {
    let sum = LinearSum::of(tree.exprs(), tree.axis_index(axis))?;
    let stride = |id: LoopId| {
        sum.terms()
            .find(|&(atom, _)| tree.exprs().get(atom) == Expr::Var(LoopTree::var_of(id)))
            .map(|(_, coefficient)| coefficient)
    };
    let mut strides: Vec<(i64, LoopId)> =
        columns.iter().map(|&id| Some((stride(id)?, id))).collect::<Option<_>>()?;
    strides.sort_unstable();
    let mut expected = 1_i64;
    for &(stride, id) in &strides {
        if stride != expected {
            return None;
        }
        expected = expected.checked_mul(i64::try_from(tree.loops()[id].extent.get()).ok()?)?;
    }
    Some(strides.into_iter().map(|(_, id)| id).collect())
}

/// The elements of `RUN_BYTES` of the output's type.
fn run_length(compute: &ComputeDef) -> Result<Dim, StagingError> {
    let element = compute.outputs()[0].dtype.element_size().get();
    let run = Dim::new(RUN_BYTES / element);
    if !RUN_BYTES.is_multiple_of(element) {
        return Err(StagingError::Run { run });
    }
    Ok(run)
}

impl LoopAnnotation {
    /// Whether the loop runs on a thread axis inside a block.
    pub(crate) const fn is_thread(self) -> bool {
        matches!(self, Self::Bound(axis) if !axis.is_block())
    }
}
