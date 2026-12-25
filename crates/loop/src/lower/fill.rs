//! The block's threads filling a staged tile from its input, between two
//! barriers: run `r` of the tile's adjacent elements by thread `r mod T` in
//! round `r div T`. A run is 16, 8 or 4 bytes where the tile and its input
//! allow, started as one asynchronous copy that lands at a wait before the
//! second barrier, zero outside the input (D63); of a widened tile, 8 or 4
//! elements, unpacked and cast in registers between a load and a store of
//! them all (D172); and otherwise one element, loaded and stored.

use super::cache::{Tile, TileContents, tile_size};
use super::context::Lowerer;
use super::widened_fill::widened_runs;
use crate::compute::{Scalar, TensorParamId, VarName};
use crate::expr::{ExprId, Interval, VarId};
use crate::schedule::{LoopAnnotation, LoopId, ThreadAxis};
use crate::stmt::{BufferId, Condition, ForKind, KernelVar, Stmt, ValueExpr};
use ptxc_core::{ByteDType, Dim, Idx};

/// The runs a thread copies at once where a tile allows, longest first:
/// the sizes of `cp.async`, whose 16-byte copies CUTLASS's tile iterators
/// make.
const RUN_BYTES: [u64; 3] = [16, 8, 4];

/// How a thread copies its run: as one asynchronous copy; into a widened
/// tile, by way of registers; or, for one element, with a load and a store.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RunCopy {
    Async,
    Widened,
    Direct,
}

/// The adjacent elements a thread copies at once, and how.
#[derive(Clone, Copy)]
pub(super) struct Run {
    length: u64,
    copy: RunCopy,
}

impl Run {
    /// The elements copied at once, if the run is cast on its way into a
    /// widened tile.
    pub(super) fn widened_length(self) -> Option<u64> {
        (self.copy == RunCopy::Widened).then_some(self.length)
    }
}

/// Where a run is copied from and to.
pub(super) struct RunPlace {
    /// Its first element's position in the tile's buffer.
    pub(super) target: ExprId,
    /// The input's buffer, and its first element's position there.
    pub(super) from: (BufferId, ExprId),
    /// The tile's coordinates of its first element.
    pub(super) coordinates: Vec<ExprId>,
    /// The conditions for it to lie in the input.
    pub(super) in_input: Vec<Condition>,
}

impl Lowerer<'_, '_> {
    /// `body` after a barrier, the filling of `tiles` for the iteration of
    /// `var`'s loop, where it needs them, a wait for their asynchronous
    /// copies, and another barrier. The first barrier keeps the fill from
    /// overwriting elements the previous iteration's body may still be
    /// reading.
    pub(super) fn fill_before(&mut self, tiles: &[Tile], var: VarId, body: Stmt) -> Stmt {
        if tiles.is_empty() {
            return body;
        }
        let runs: Vec<Run> = tiles.iter().map(|tile| self.run(tile)).collect();
        let fills =
            tiles.iter().zip(&runs).map(|(tile, &run)| self.fill(tile, run, None)).collect();
        let here = self.kernel.exprs.var(var);
        let mut steps = vec![Stmt::Barrier, self.when_needed(var, here, Stmt::Seq(fills))];
        if runs.iter().any(|run| run.copy == RunCopy::Async) {
            steps.extend([Stmt::AsyncCommit, Stmt::AsyncWait { pending: 0 }]);
        }
        steps.extend([Stmt::Barrier, body]);
        Stmt::Seq(steps)
    }

    /// `fills`, the copies of the iteration of `var`'s loop where `var` is
    /// `at`, only where that iteration needs its tiles, as its loop's fill
    /// guard says, if it has one.
    pub(super) fn when_needed(&mut self, var: VarId, at: ExprId, fills: Stmt) -> Stmt {
        let Some(&guard) = self.fill_guards.get(&LoopId::new(var.index())) else { return fills };
        let [index, bound] = [guard.index, guard.bound].map(|id| {
            let substituted = self.kernel.exprs.substitute(id, var, at);
            self.simplify(substituted)
        });
        Stmt::If { condition: Condition { index, bound }, then: Box::new(fills), otherwise: None }
    }

    /// The block's threads copying `tile` from its input in runs of `run`,
    /// into its buffer from `start`, or the first element without one: run
    /// `r` by thread `r mod T` in round `r div T`, for `T` threads. A tile
    /// no larger than the block takes one round, with no loop.
    pub(super) fn fill(&mut self, tile: &Tile, run: Run, start: Option<ExprId>) -> Stmt {
        self.each_round(tile, run, ForKind::Serial, |this, round| {
            this.fill_round(tile, round, (run, start), |this, place| match run.copy {
                RunCopy::Async => Stmt::AsyncCopy {
                    target: tile.buffer,
                    target_index: place.target,
                    source: place.from.0,
                    source_index: place.from.1,
                    run: Dim::new(run.length),
                    bounds: place.in_input,
                },
                RunCopy::Widened => this.widened_run_copy(tile, run.length, &place),
                RunCopy::Direct => this.element_copy(&tile.contents, tile.buffer, place),
            })
        })
    }

    /// `copy` in each round of the block's threads over `tile` in runs of
    /// `run`, in a loop of `kind`, or with no loop where one round is all.
    pub(super) fn each_round(
        &mut self,
        tile: &Tile,
        run: Run,
        kind: ForKind,
        copy: impl FnOnce(&mut Self, (ExprId, Dim)) -> Stmt,
    ) -> Stmt {
        let rounds = rounds(tile, run);
        if rounds.get() == 1 {
            let only = self.constant(0);
            return copy(self, (only, rounds));
        }
        let (var, round) = self.fill_var(tile.contents.tensor, "fill", rounds);
        let body = Box::new(copy(self, (round, rounds)));
        Stmt::For { var, extent: rounds, kind, body }
    }

    /// How `tile` is copied: in the longest of `RUN_BYTES`, or of
    /// `widened_runs` where the tile is widened, as an asynchronous copy
    /// moves bytes as they are, that its rows hold whole (`holds_runs`); and
    /// one element where none is, where the tile's padding is not zero,
    /// which a run does not fill, or where the input is empty, so every
    /// element is padding.
    pub(super) fn run(&self, tile: &Tile) -> Run {
        let dtype = self.compute.inputs()[tile.contents.tensor].dtype;
        let nonzero_padding =
            tile.contents.padding.is_some_and(|padding| padding != Scalar::zero(dtype));
        let element = tile.contents.held.element_size().get();
        let (length, copy) = if nonzero_padding || self.is_empty(tile.contents.tensor) {
            (None, RunCopy::Direct)
        } else if ByteDType::new(dtype) == Some(tile.contents.held) {
            let mut lengths = RUN_BYTES.iter().map(|bytes| bytes / element);
            let length = lengths.find(|&run| self.holds_runs(tile, run)).unwrap_or(1);
            (Some(length).filter(|run| RUN_BYTES.contains(&(run * element))), RunCopy::Async)
        } else {
            let length =
                widened_runs(dtype, tile.contents.held).find(|&run| self.holds_runs(tile, run));
            (length, RunCopy::Widened)
        };
        let single = Run { length: 1, copy: RunCopy::Direct };
        length.map_or(single, |length| Run { length, copy })
    }

    /// Whether each run of `length` elements lies in one row of `tile`,
    /// aligned, and is adjacent in one row of its input, aligned: the
    /// length divides the tile's innermost extent, its buffer's rows and
    /// its origin's innermost coordinate.
    fn holds_runs(&self, tile: &Tile, length: u64) -> bool {
        let (Some(extent), Some(row), Some(&origin)) =
            (tile.extents.last(), tile.stored.last(), tile.origin.last())
        else {
            return false;
        };
        extent.get().is_multiple_of(length)
            && row.get().is_multiple_of(length)
            && self.kernel.exprs.is_multiple_of(origin, length)
            && self.runs_in_input(&tile.contents, length)
    }

    /// Each thread's `copy` of its run of `tile` in `round` of `rounds`, into
    /// the buffer from `start`. A run starts at a multiple of its length in
    /// rows of the tile and the input whose extents are multiples of it, so
    /// its first element's bounds are all of its elements'.
    pub(super) fn fill_round(
        &mut self,
        tile: &Tile,
        (round, rounds): (ExprId, Dim),
        (run, start): (Run, Option<ExprId>),
        copy: impl FnOnce(&mut Self, RunPlace) -> Stmt,
    ) -> Stmt {
        let index = self.tile_element(round, rounds);
        let first = self.scaled(index, run.length);
        let along = self.walked_fastest(tile, run);
        let (locals, place) = self.walked(first, tile, along);
        let coordinates = self.places_from(&tile.origin, &locals);
        // Unsimplified, so the guard on the run's index bounds the copy.
        let target = start.map_or(place, |start| self.kernel.exprs.add(start, place));
        let place = self.input_place(&tile.contents, coordinates, target);
        let copy = copy(self, place);
        self.within(index, Dim::new(tile_size(&tile.extents) / run.length), copy)
    }

    /// Where the run of a tile of `contents` whose first element is at
    /// `coordinates` is copied from, to `target`.
    pub(super) fn input_place(
        &mut self,
        contents: &TileContents,
        coordinates: Vec<ExprId>,
        target: ExprId,
    ) -> RunPlace {
        let read = self.tile_read(contents, &coordinates);
        let param = &self.compute.inputs()[contents.tensor];
        let (dims, layout) = (param.shape.dims().to_vec(), param.layout);
        let position = self.global_position(&read, &dims, layout);
        let from = (self.input_buffer(contents.tensor), self.simplify(position));
        let mut in_input = Vec::new();
        for (value, bound) in self.read_ranges(contents, &coordinates, &read).into_iter().rev() {
            in_input.extend(self.open_bounds(value, bound));
        }
        RunPlace { target, from, coordinates, in_input }
    }

    /// The element of `buffer`, a tile of `contents`, at `place`'s target,
    /// stored from the input where every one of the place's bounds holds,
    /// after setting it to what holds outside the input: a padded load's
    /// padding, or zero, as an asynchronous copy fills it. A tile thus holds
    /// every element, so an `mma`, or an update left unguarded (D76), over a
    /// tile overhanging its input reads zeros there. From an empty input only
    /// that is stored, as there is nothing to copy.
    pub(super) fn element_copy(
        &mut self,
        contents: &TileContents,
        buffer: BufferId,
        place: RunPlace,
    ) -> Stmt {
        let RunPlace { target: first, from: (_, position), coordinates, in_input } = place;
        let element = self.input_element(contents.tensor, position);
        let value = self.held_value(contents, &coordinates, &element);
        let copied = Stmt::Store { buffer, index: first, value };
        let guarded = guarded_by(in_input, copied);
        let outside = contents.padding.map_or_else(
            || ValueExpr::Const(Scalar::zero(contents.held.get())),
            |padding| self.held_value(contents, &coordinates, &ValueExpr::Const(padding.held())),
        );
        let set = Stmt::Store { buffer, index: first, value: outside };
        if self.is_empty(contents.tensor) { set } else { Stmt::Seq(vec![set, guarded]) }
    }

    /// Whether `tensor` has an empty axis, so holds no element.
    pub(super) fn is_empty(&self, tensor: TensorParamId) -> bool {
        self.compute.inputs()[tensor].shape.dims().iter().any(|dim| dim.get() == 0)
    }

    /// `id * factor`, left unsimplified for `id`'s guard to bound it.
    pub(super) fn scaled(&mut self, id: ExprId, factor: u64) -> ExprId {
        if factor == 1 {
            return id;
        }
        let factor = self.extent(Dim::new(factor));
        self.kernel.exprs.mul(id, factor)
    }

    /// A new loop variable over `extent`, named for filling `tensor`'s
    /// tile and its `role`, and its expression.
    pub(super) fn fill_var(
        &mut self,
        tensor: TensorParamId,
        role: &str,
        extent: Dim,
    ) -> (VarId, ExprId) {
        let name = VarName::new(format!("{}_{role}", self.compute.inputs()[tensor].name));
        let var = self.kernel.vars.push(KernelVar::Loop(name));
        if let Some(range) = Interval::of_loop(extent) {
            self.insert_range(var, range);
        }
        (var, self.kernel.exprs.var(var))
    }

    /// The tile element the thread copies in `round` of `rounds`:
    /// `round * T + t`, for `T` threads and the thread's position `t` in
    /// its block, x fastest.
    pub(super) fn tile_element(&mut self, round: ExprId, rounds: Dim) -> ExprId {
        let tree = self.tree;
        let axes = [ThreadAxis::ThreadZ, ThreadAxis::ThreadY, ThreadAxis::ThreadX];
        let mut indices = vec![round];
        let mut extents = vec![rounds];
        for axis in axes {
            indices.push(self.axis_thread(axis));
            extents.push(Dim::new(tree.axis_extent(axis)));
        }
        self.linearize(&indices, &extents)
    }

    /// The thread's index on `axis`: the variable of the loop bound to it,
    /// a tensorized nest's lane on `threadIdx.x`, or 0.
    fn axis_thread(&mut self, axis: ThreadAxis) -> ExprId {
        let tree = self.tree;
        let bound = tree
            .nest()
            .iter()
            .find(|&&id| tree.loops()[id].annotation == LoopAnnotation::Bound(axis));
        match (bound, self.lane) {
            (Some(&id), _) => self.kernel.exprs.var(VarId::new(id.index())),
            (None, Some(lane)) if axis == ThreadAxis::ThreadX => self.kernel.exprs.var(lane),
            _ => self.constant(0),
        }
    }

    /// The coordinate of `tile` its fill walks fastest, where not its last:
    /// one its input stores adjacent, where no run longer than one element
    /// fits, so a warp's copies read adjacent elements, as CUTLASS's tile
    /// iterators read a transposed operand, and write a column of the tile.
    fn walked_fastest(&self, tile: &Tile, run: Run) -> Option<usize> {
        if run.length != 1 {
            return None;
        }
        let last = tile.extents.len().checked_sub(1)?;
        self.input_adjacent_coordinate(&tile.contents).filter(|&along| along != last)
    }

    /// The place in `tile` of the `element`th element its fill walks, row-
    /// major or with coordinate `along` fastest: its coordinates from the
    /// tile's origin, and its position in the tile's buffer.
    fn walked(
        &mut self,
        element: ExprId,
        tile: &Tile,
        along: Option<usize>,
    ) -> (Vec<ExprId>, ExprId) {
        let locals = match along {
            None => self.delinearize(element, &tile.extents),
            Some(along) => {
                let chunk = banked_rows(row_bytes(tile, along), tile.extents[along].get());
                self.delinearized_along(element, &tile.extents, (along, chunk))
            }
        };
        // Walked row-major, a tile stored dense is at its own elements' places.
        let is_own_place = along.is_none() && tile.stored == tile.extents;
        let place = if is_own_place { element } else { self.linearize(&locals, &tile.stored) };
        (locals, place)
    }

    /// The coordinates in `extents` of flat position `flat` in an order
    /// with coordinate `along` walked `chunk` at a time innermost, its
    /// chunks outermost, and the others row-major between.
    fn delinearized_along(
        &mut self,
        flat: ExprId,
        extents: &[Dim],
        (along, chunk): (usize, u64),
    ) -> Vec<ExprId> {
        let chunks = Dim::new(extents[along].get() / chunk);
        let others: Vec<usize> = (0..extents.len()).filter(|&at| at != along).collect();
        let mut walked = vec![chunks];
        walked.extend(others.iter().map(|&at| extents[at]));
        walked.push(Dim::new(chunk));
        let parts = self.delinearize(flat, &walked);
        // `walked` has the chunks, the others and the chunk, so this matches.
        let [chunk_index, middle @ .., within] = parts.as_slice() else { return parts };
        let scaled = self.scaled(*chunk_index, chunk);
        let along_local = self.kernel.exprs.add(scaled, *within);
        let mut placed: Vec<(usize, ExprId)> =
            others.into_iter().zip(middle.iter().copied()).collect();
        placed.push((along, self.simplify(along_local)));
        placed.sort_unstable_by_key(|&(at, _)| at);
        placed.into_iter().map(|(_, local)| local).collect()
    }

    /// The coordinates `offsets` from `origin`.
    pub(super) fn places_from(&mut self, origin: &[ExprId], offsets: &[ExprId]) -> Vec<ExprId> {
        let mut coordinates = Vec::new();
        for (&first, &offset) in origin.iter().zip(offsets) {
            let coordinate = self.kernel.exprs.add(first, offset);
            coordinates.push(self.simplify(coordinate));
        }
        coordinates
    }

    /// `body` under `0 <= index < bound`, checking only the sides the
    /// loops' ranges leave open.
    pub(super) fn within(&mut self, index: ExprId, bound: Dim, body: Stmt) -> Stmt {
        let open = self.open_bounds(index, bound);
        guarded_by(open, body)
    }

    /// The conditions of `0 <= index < bound` the loops' ranges leave
    /// open, the upper bound first.
    pub(super) fn open_bounds(&mut self, index: ExprId, bound: Dim) -> Vec<Condition> {
        let known = self.bounds(index);
        let mut open = Vec::new();
        if known.is_none_or(|known| i128::from(known.max()) >= i128::from(bound.get())) {
            open.push(Condition { index, bound: self.extent(bound) });
        }
        if known.is_none_or(|known| known.min() < 0) {
            // `0 <= index` as `-index < 1`: an `If` compares only one way.
            let negated = self.negated(index);
            open.push(Condition { index: self.simplify(negated), bound: self.constant(1) });
        }
        open
    }
}

/// The rounds in which the block's threads copy `tile`, a run of `run` each.
pub(super) fn rounds(tile: &Tile, run: Run) -> Dim {
    let runs = tile_size(&tile.extents) / run.length;
    // Validation's thread count is at least 1: an empty loop cannot be bound.
    Dim::new(runs.div_ceil(u64::from(tile.threads.get())))
}

/// The bytes one step of coordinate `along` moves in `tile`'s buffer.
fn row_bytes(tile: &Tile, along: usize) -> u64 {
    let elements: u64 = tile.stored[along + 1..].iter().map(|dim| dim.get()).product();
    elements * tile.contents.held.element_size().get()
}

/// The bytes shared memory's banks serve in one wavefront: 32 words.
const BANK_ROW_BYTES: u64 = 128;

/// How many of `extent` rows, `row_bytes` apart, a warp's fill writes down
/// a column before moving to the next: as many as start in different
/// banks, so the warp's writes to that many columns of them fall in
/// different banks too (D98). Rows a multiple of a wavefront apart, or an
/// amount not dividing one, take the whole column.
const fn banked_rows(row_bytes: u64, extent: u64) -> u64 {
    let offset = row_bytes % BANK_ROW_BYTES;
    if offset == 0 || !BANK_ROW_BYTES.is_multiple_of(offset) {
        return extent;
    }
    let rows = BANK_ROW_BYTES / offset;
    if rows < extent && extent.is_multiple_of(rows) { rows } else { extent }
}

/// `body` inside an `If` for each of `conditions`, the first innermost.
pub(super) fn guarded_by(conditions: Vec<Condition>, body: Stmt) -> Stmt {
    conditions.into_iter().fold(body, |then, condition| Stmt::If {
        condition,
        then: Box::new(then),
        otherwise: None,
    })
}

#[cfg(test)]
mod tests {
    use super::banked_rows;

    #[test]
    fn a_column_is_walked_as_many_rows_at_a_time_as_start_in_different_banks() {
        // Rows of 64 f32 padded by 4 start 4 banks apart: 8 of 16 at a time.
        assert_eq!(banked_rows(68 * 4, 16), 8);
        // Padded by 2, 2 banks apart: all 16.
        assert_eq!(banked_rows(66 * 4, 16), 16);
        // 8 rows 4 banks apart fill a wavefront, so an 8-deep tile is whole.
        assert_eq!(banked_rows(68 * 4, 8), 8);
    }

    #[test]
    fn rows_a_wavefront_apart_or_off_its_divisors_take_the_whole_column() {
        assert_eq!(banked_rows(64 * 4, 16), 16);
        assert_eq!(banked_rows(67 * 4, 16), 16);
        // 8 rows to a wavefront do not divide 12.
        assert_eq!(banked_rows(68 * 4, 12), 12);
    }
}
