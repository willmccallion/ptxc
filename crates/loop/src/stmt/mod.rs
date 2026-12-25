//! `Stmt`: the lowered loop nest.

mod buffer;
mod fragment;
mod kernel;
mod swizzle;
mod value_expr;

pub use buffer::{Access, Buffer, BufferId, FragmentShape, MemScope};
pub use fragment::{FragmentTile, TileAccess, TileOrder};
pub use kernel::{KernelParam, KernelVar, LaunchShape, LoweredKernel};
pub use swizzle::{Fold, Swizzle};
pub use value_expr::ValueExpr;
pub(crate) use value_expr::is_predicate;

use crate::compute::{ReduceOp, Scalar};
use crate::expr::{ExprId, VarId};
use ptxc_core::Dim;
use ptxc_target::MmaInstruction;

/// How a `For` runs its iterations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ForKind {
    /// One after another.
    Serial,
    /// Fully unrolled.
    Unrolled,
    /// As one vector operation.
    Vectorized,
}

/// `index < bound`, over index expressions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Condition {
    /// The left side.
    pub index: ExprId,
    /// The bound it must stay below.
    pub bound: ExprId,
}

/// A statement of a lowered kernel: an owned tree, as TVM's TIR (D4).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Stmt {
    /// Statements in order.
    Seq(Vec<Self>),
    /// `var` from 0 to `extent - 1`.
    For {
        /// The loop variable.
        var: VarId,
        /// The iterations; shapes are static (D3).
        extent: Dim,
        /// How the iterations run.
        kind: ForKind,
        /// The body.
        body: Box<Self>,
    },
    /// `then` where `condition` holds, and `otherwise`, if any, where it
    /// does not, as TVM's `IfThenElse`.
    If {
        /// The condition.
        condition: Condition,
        /// The statement it guards.
        then: Box<Self>,
        /// The statement run where the condition fails.
        otherwise: Option<Box<Self>>,
    },
    /// Binds `var` to the index `value` for `body`, as TVM's `LetStmt`
    /// does: a loop's iteration run on its own.
    Let {
        /// The variable bound.
        var: VarId,
        /// Its value.
        value: ExprId,
        /// Where it is bound.
        body: Box<Self>,
    },
    /// `buffer`, a shared or local buffer, for the extent of `body`.
    Alloc {
        /// The buffer.
        buffer: BufferId,
        /// Where it is live.
        body: Box<Self>,
    },
    /// Binds `var` to the integer `buffer[index]` for `body`, as a gather
    /// reads its index.
    LoadIndex {
        /// The variable bound.
        var: VarId,
        /// The integer buffer read.
        buffer: BufferId,
        /// The element's flat position.
        index: ExprId,
        /// Where `var` is bound.
        body: Box<Self>,
    },
    /// `buffer[index] = value`.
    Store {
        /// The buffer written.
        buffer: BufferId,
        /// The element's flat position.
        index: ExprId,
        /// The value stored.
        value: ValueExpr,
    },
    /// Waits for every thread of the block, as `__syncthreads`.
    Barrier,
    /// Sets `target[target_index]`, a local buffer's element, to the
    /// `source[source_index]` of the lane's `partner` in the warp, as
    /// `shfl.sync` does; the whole warp executes it at once.
    Shuffle {
        /// The local buffer written.
        target: BufferId,
        /// The element written.
        target_index: ExprId,
        /// The local buffer read, in the other lane.
        source: BufferId,
        /// The element read.
        source_index: ExprId,
        /// The lane the value comes from.
        partner: LanePartner,
    },
    /// Starts copying `run` adjacent elements of `source`, a global buffer,
    /// from `source_index` into `target`, a shared buffer, from
    /// `target_index`, as `cp.async` does: zeros where any of `bounds`
    /// fails. The elements land only once a wait completes the group the
    /// copy is committed in; until then they may not be read or written.
    AsyncCopy {
        /// The shared buffer written.
        target: BufferId,
        /// The first element written.
        target_index: ExprId,
        /// The global buffer read.
        source: BufferId,
        /// The first element read.
        source_index: ExprId,
        /// The adjacent elements copied.
        run: Dim,
        /// The conditions under which the elements are copied rather than
        /// zero.
        bounds: Vec<Condition>,
    },
    /// Closes the thread's group of asynchronous copies started since the
    /// last, as `cp.async.commit_group`.
    AsyncCommit,
    /// Waits until at most `pending` of the thread's committed groups are
    /// still in flight, as `cp.async.wait_group`; the copies of every
    /// other group have landed.
    AsyncWait {
        /// The groups that may stay in flight.
        pending: u32,
    },
    /// Sets every element of `fragment` to `value`; the whole warp
    /// executes it at once.
    FragmentFill {
        /// The fragment's tile.
        fragment: FragmentTile,
        /// The value of every element.
        value: Scalar,
    },
    /// Loads `fragment`'s tile from `source`, a shared buffer, at `at`; the
    /// whole warp executes it at once.
    FragmentLoad {
        /// The fragment's tile loaded.
        fragment: FragmentTile,
        /// The shared buffer the tile is in.
        source: BufferId,
        /// Where the tile is in `source`.
        at: TileAccess,
    },
    /// `accumulator += a · b` on fragments, as `instruction` computes it;
    /// the whole warp executes it at once. The interpreter adds the exact
    /// products to the accumulator in `k` order and rounds once; hardware
    /// sums them its own way, so the two agree exactly where the sum is
    /// exact in any order (D58).
    Mma {
        /// The shape and types.
        instruction: MmaInstruction,
        /// The `m × k` multiplicand.
        a: FragmentTile,
        /// The `k × n` multiplicand.
        b: FragmentTile,
        /// The `m × n` accumulator, read and written.
        accumulator: FragmentTile,
    },
    /// Combines each row of `source`'s tile into that row of `rows`, a
    /// one-column fragment of as many rows: `rows[r] = op(rows[r], op over
    /// every column c of source[r, c])`, as FlashAttention-2 takes each
    /// row's maximum and sum of its scores; the whole warp executes it at
    /// once. The interpreter sums exactly and rounds once; the lanes
    /// combine their parts their own way, so the two agree exactly where
    /// the sum is exact in any order, as `Mma`'s do (D114).
    FragmentReduceRows {
        /// How the elements combine.
        op: ReduceOp,
        /// The tile reduced.
        source: FragmentTile,
        /// Each row's running result, read and written.
        rows: FragmentTile,
    },
    /// Sets each element of `fragment`'s tile to `value`, which reads the
    /// element as `ValueExpr::Element(fragment.buffer)`, its place as `row`
    /// and `column`, and the elements beside it in other fragments as
    /// `ValueExpr::Aligned`, as FlashAttention-2 exponentiates its scores
    /// and rescales its accumulators in registers; the whole warp executes
    /// it at once.
    FragmentUpdate {
        /// The fragment's tile, read and written.
        fragment: FragmentTile,
        /// The element's row.
        row: VarId,
        /// The element's column.
        column: VarId,
        /// Each element's new value.
        value: ValueExpr,
    },
    /// Sets `target`'s `m × k` tile from `source`'s `m × n` tiles side by
    /// side, from `source.tile` on: `target[r, c] = source[tile + c / n][r,
    /// c % n]`, converted to `target`'s type, as FlashAttention-2 hands its
    /// probabilities from one `mma`'s accumulator to the next one's
    /// multiplicand without leaving registers; the whole warp executes it
    /// at once.
    FragmentPack {
        /// The first of the tiles packed.
        source: FragmentTile,
        /// The tile set.
        target: FragmentTile,
    },
    /// Runs `body` once for each element of `fragment`'s tile, with `row`
    /// and `column` its position and `ValueExpr::Element` its value. The
    /// warp's lanes share the elements as code generation chooses, so each
    /// element's `body` runs in one lane.
    FragmentEach {
        /// The fragment's tile.
        fragment: FragmentTile,
        /// The element's row.
        row: VarId,
        /// The element's column.
        column: VarId,
        /// What each element runs.
        body: Box<Self>,
    },
}

/// How many lanes apart two lanes of a warp are: 1 to 31.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct LaneOffset(u32);

impl LaneOffset {
    /// The offset `lanes`, if it is from 1 to 31.
    pub const fn new(lanes: u32) -> Option<Self> {
        if lanes >= 1 && lanes < WARP_LANES { Some(Self(lanes)) } else { None }
    }

    /// The lanes.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The lane of its warp a lane takes a shuffle's value from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LanePartner {
    /// The lane the offset above, or itself where that is past the warp's
    /// last, as `shfl.sync.down` takes.
    Above(LaneOffset),
    /// The lane whose number differs in the offset's bits, which takes this
    /// one's in return: a butterfly, as `shfl.sync.bfly` takes.
    Across(LaneOffset),
}

impl LanePartner {
    /// The partner of lane `lane` of a warp.
    pub(crate) const fn of(self, lane: u32) -> u32 {
        match self {
            Self::Above(offset) if lane + offset.get() < WARP_LANES => lane + offset.get(),
            Self::Above(_) => lane,
            Self::Across(offset) => lane ^ offset.get(),
        }
    }
}

/// The lanes of a warp.
pub const WARP_LANES: u32 = 32;

impl Stmt {
    /// Whether `self` or any statement inside it is an `Mma`.
    pub(crate) fn has_mma(&self) -> bool {
        match self {
            Self::Seq(statements) => statements.iter().any(Self::has_mma),
            Self::For { body, .. }
            | Self::Let { body, .. }
            | Self::Alloc { body, .. }
            | Self::LoadIndex { body, .. }
            | Self::FragmentEach { body, .. } => body.has_mma(),
            Self::If { then, otherwise, .. } => {
                then.has_mma() || otherwise.as_ref().is_some_and(|otherwise| otherwise.has_mma())
            }
            Self::Mma { .. } => true,
            Self::Store { .. }
            | Self::Shuffle { .. }
            | Self::Barrier
            | Self::FragmentFill { .. }
            | Self::FragmentLoad { .. }
            | Self::FragmentReduceRows { .. }
            | Self::FragmentUpdate { .. }
            | Self::FragmentPack { .. }
            | Self::AsyncCopy { .. }
            | Self::AsyncCommit
            | Self::AsyncWait { .. } => false,
        }
    }

    /// Whether `self` reads `buffer`, in a stored value or a gather index.
    pub(crate) fn reads(&self, buffer: BufferId) -> bool {
        match self {
            Self::Seq(statements) => statements.iter().any(|statement| statement.reads(buffer)),
            Self::For { body, .. } | Self::Let { body, .. } | Self::Alloc { body, .. } => {
                body.reads(buffer)
            }
            Self::If { then, otherwise, .. } => {
                then.reads(buffer)
                    || otherwise.as_ref().is_some_and(|otherwise| otherwise.reads(buffer))
            }
            Self::LoadIndex { buffer: read, body, .. } => *read == buffer || body.reads(buffer),
            Self::Store { value, .. } => value.reads(buffer),
            Self::Barrier
            | Self::FragmentFill { .. }
            | Self::AsyncCommit
            | Self::AsyncWait { .. } => false,
            Self::AsyncCopy { source, .. }
            | Self::FragmentLoad { source, .. }
            | Self::Shuffle { source, .. } => *source == buffer,
            Self::Mma { a, b, accumulator, .. } => {
                [a, b, accumulator].iter().any(|operand| operand.buffer == buffer)
            }
            Self::FragmentReduceRows { source, rows: other, .. }
            | Self::FragmentPack { source, target: other } => {
                source.buffer == buffer || other.buffer == buffer
            }
            Self::FragmentUpdate { fragment, value, .. } => {
                fragment.buffer == buffer || value.reads(buffer)
            }
            Self::FragmentEach { fragment, body, .. } => {
                fragment.buffer == buffer || body.reads(buffer)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BufferId, Condition, ForKind, FragmentTile, Stmt, TileAccess, TileOrder, ValueExpr,
    };
    use crate::compute::{BinaryOp, ReduceOp, Scalar};
    use crate::expr::{ExprId, VarId};
    use ptxc_core::{DType, Dim, Idx};
    use ptxc_target::{MmaInstruction, MmaShape};

    #[test]
    fn a_value_lists_every_load_in_it_with_its_index() {
        let (first, second) = (ExprId::new(1), ExprId::new(2));
        let load =
            |buffer, index| Box::new(ValueExpr::Load { buffer: BufferId::new(buffer), index });
        let sum = Box::new(ValueExpr::Binary(BinaryOp::Add, load(1, second), load(2, first)));
        let value =
            ValueExpr::Select { condition: load(0, first), then: sum, otherwise: load(3, first) };

        let loads = value.loads();

        let expected = [(0, first), (1, second), (2, first), (3, first)];
        assert_eq!(loads, expected.map(|(buffer, index)| (BufferId::new(buffer), index)));
    }

    #[test]
    fn a_4_bit_integer_loads_and_reads_what_its_pair_does() {
        let index = ExprId::new(1);
        let pair = Box::new(ValueExpr::Load { buffer: BufferId::new(2), index });
        let int4 = ValueExpr::Int4 { pair, half: ExprId::new(0) };

        assert_eq!(int4.loads(), [(BufferId::new(2), index)]);
        assert_eq!([2, 0].map(|buffer| int4.reads(BufferId::new(buffer))), [true, false]);
    }

    fn store_loading(buffer: usize) -> Stmt {
        let index = ExprId::new(0);
        let value = ValueExpr::Load { buffer: BufferId::new(buffer), index };
        Stmt::Store { buffer: BufferId::new(9), index, value }
    }

    fn gather(buffer: usize, body: Stmt) -> Stmt {
        let (var, index) = (VarId::new(0), ExprId::new(0));
        Stmt::LoadIndex { var, buffer: BufferId::new(buffer), index, body: Box::new(body) }
    }

    #[test]
    fn a_statement_reads_what_its_values_and_gathers_load() {
        let tile = BufferId::new(1);

        assert!(store_loading(1).reads(tile));
        assert!(!store_loading(2).reads(tile));
        assert!(!Stmt::Barrier.reads(tile));
        assert!(gather(1, Stmt::Barrier).reads(tile));
        assert!(gather(2, store_loading(1)).reads(tile));
        assert!(!gather(2, store_loading(2)).reads(tile));
    }

    #[test]
    fn a_fragment_statement_reads_the_buffers_it_copies_or_multiplies_from() {
        let at =
            TileAccess { origin: ExprId::new(0), stride: Dim::new(16), order: TileOrder::RowMajor };
        let buffer = BufferId::new;
        let whole = |index| FragmentTile { buffer: buffer(index), tile: ExprId::new(0) };
        let load = Stmt::FragmentLoad { fragment: whole(1), source: buffer(2), at };
        let fill = Stmt::FragmentFill { fragment: whole(1), value: Scalar::bool(false) };
        let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
        let instruction =
            MmaInstruction { shape, multiplicands: DType::F16, accumulator: DType::F32 };
        let mma = Stmt::Mma { instruction, a: whole(3), b: whole(4), accumulator: whole(5) };

        assert_eq!([load.reads(buffer(2)), load.reads(buffer(1))], [true, false]);
        assert!(!fill.reads(buffer(1)));
        assert!((3..=5).all(|operand| mma.reads(buffer(operand))) && !mma.reads(buffer(6)));
        let each = |body| Stmt::FragmentEach {
            fragment: whole(1),
            row: VarId::new(0),
            column: VarId::new(1),
            body: Box::new(body),
        };
        assert!(each(Stmt::Barrier).reads(buffer(1)));
        assert!(each(store_loading(7)).reads(buffer(7)));
        assert!(!each(Stmt::Barrier).reads(buffer(7)));
        let reduce =
            Stmt::FragmentReduceRows { op: ReduceOp::Max, source: whole(1), rows: whole(2) };
        let pack = Stmt::FragmentPack { source: whole(1), target: whole(2) };
        for combined in [reduce, pack] {
            let read = [1, 2, 3].map(|index| combined.reads(buffer(index)));
            assert_eq!(read, [true, true, false]);
        }
        let update = |value| Stmt::FragmentUpdate {
            fragment: whole(1),
            row: VarId::new(0),
            column: VarId::new(1),
            value,
        };
        let loading = ValueExpr::Load { buffer: buffer(7), index: ExprId::new(0) };
        assert!(update(ValueExpr::Const(Scalar::f32(0.0))).reads(buffer(1)));
        assert!(update(loading.clone()).reads(buffer(7)));
        assert!(!update(loading).reads(buffer(8)));
    }

    #[test]
    fn a_statement_has_an_mma_where_any_statement_inside_it_is_one() {
        let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(16) };
        let instruction =
            MmaInstruction { shape, multiplicands: DType::F16, accumulator: DType::F32 };
        let whole = |index| FragmentTile { buffer: BufferId::new(index), tile: ExprId::new(0) };
        let mma = Stmt::Mma { instruction, a: whole(0), b: whole(1), accumulator: whole(2) };
        let (var, index) = (VarId::new(0), ExprId::new(0));
        let around = |body: Stmt| {
            [
                Stmt::Seq(vec![Stmt::Barrier, body.clone()]),
                Stmt::For {
                    var,
                    extent: Dim::new(2),
                    kind: ForKind::Serial,
                    body: Box::new(body.clone()),
                },
                Stmt::If {
                    condition: Condition { index, bound: index },
                    then: Box::new(body.clone()),
                    otherwise: None,
                },
                Stmt::If {
                    condition: Condition { index, bound: index },
                    then: Box::new(Stmt::Barrier),
                    otherwise: Some(Box::new(body.clone())),
                },
                Stmt::Alloc { buffer: BufferId::new(3), body: Box::new(body.clone()) },
                Stmt::LoadIndex {
                    var,
                    buffer: BufferId::new(4),
                    index,
                    body: Box::new(body.clone()),
                },
                Stmt::FragmentEach {
                    fragment: whole(2),
                    row: var,
                    column: var,
                    body: Box::new(body),
                },
            ]
        };
        let fill = Stmt::FragmentFill { fragment: whole(2), value: Scalar::bool(false) };

        assert!(around(mma).iter().all(Stmt::has_mma));
        assert!(!around(store_loading(1)).iter().any(Stmt::has_mma));
        assert!(!fill.has_mma() && !Stmt::Barrier.has_mma());
    }

    #[test]
    fn a_statement_reads_what_any_statement_inside_it_reads() {
        let (tile, index) = (BufferId::new(1), ExprId::new(0));
        let inside = |body: Stmt| {
            [
                Stmt::Seq(vec![Stmt::Barrier, body.clone()]),
                Stmt::For {
                    var: VarId::new(0),
                    extent: Dim::new(2),
                    kind: ForKind::Serial,
                    body: Box::new(body.clone()),
                },
                Stmt::If {
                    condition: Condition { index, bound: index },
                    then: Box::new(body.clone()),
                    otherwise: None,
                },
                Stmt::If {
                    condition: Condition { index, bound: index },
                    then: Box::new(Stmt::Barrier),
                    otherwise: Some(Box::new(body.clone())),
                },
                Stmt::Alloc { buffer: BufferId::new(3), body: Box::new(body) },
            ]
        };

        assert!(inside(store_loading(1)).iter().all(|outer| outer.reads(tile)));
        assert!(inside(store_loading(2)).iter().all(|outer| !outer.reads(tile)));
    }
}
