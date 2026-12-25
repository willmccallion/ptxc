//! `Primitive`: one schedule step.

use super::loop_tree::LoopId;
use crate::compute::{IterVarId, TensorParamId};
use crate::stmt::Swizzle;
use ptxc_target::MmaInstruction;

/// A split's factor for one of the inner loops it makes; never zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SplitFactor(u64);

impl SplitFactor {
    /// `factor`, if it is not zero.
    pub const fn new(factor: u64) -> Option<Self> {
        if factor == 0 { None } else { Some(Self(factor)) }
    }

    /// The factor.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A software pipeline's stages: how many iterations' tiles shared memory
/// holds at once; at least 2.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StageCount(u32);

impl StageCount {
    /// `stages`, if it is at least 2.
    pub const fn new(stages: u32) -> Option<Self> {
        if stages >= 2 { Some(Self(stages)) } else { None }
    }

    /// The stages.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The unused elements after each row of a staged tile; never zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RowPadding(u64);

impl RowPadding {
    /// `elements`, if it is not zero.
    pub const fn new(elements: u64) -> Option<Self> {
        if elements == 0 { None } else { Some(Self(elements)) }
    }

    /// The elements.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A CUDA grid or block axis a loop can be bound to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ThreadAxis {
    /// `blockIdx.x`.
    BlockX,
    /// `blockIdx.y`.
    BlockY,
    /// `blockIdx.z`.
    BlockZ,
    /// `threadIdx.x`.
    ThreadX,
    /// `threadIdx.y`.
    ThreadY,
    /// `threadIdx.z`.
    ThreadZ,
}

impl ThreadAxis {
    /// Whether the axis numbers blocks rather than threads in a block.
    pub const fn is_block(self) -> bool {
        matches!(self, Self::BlockX | Self::BlockY | Self::BlockZ)
    }

    /// The axis as CUDA names it, such as `threadIdx.x`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::BlockX => "blockIdx.x",
            Self::BlockY => "blockIdx.y",
            Self::BlockZ => "blockIdx.z",
            Self::ThreadX => "threadIdx.x",
            Self::ThreadY => "threadIdx.y",
            Self::ThreadZ => "threadIdx.z",
        }
    }
}

/// One step that transforms a loop tree, as TVM's schedule primitives.
/// The compute-at and layout steps come with M3's tensor-core schedules.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Primitive {
    /// Splits a loop into an outer loop and one inner loop per factor,
    /// innermost last; the outer extent rounds up.
    Split {
        /// The loop split.
        loop_: LoopId,
        /// The inner loops' extents, outermost first.
        factors: Vec<SplitFactor>,
    },
    /// Puts the listed loops, which may be anywhere in the nest, into the
    /// positions they occupy, in the listed order.
    Reorder {
        /// The loops, in their new order.
        order: Vec<LoopId>,
    },
    /// Fuses adjacent loops, outermost first, into one.
    Fuse {
        /// The loops fused, each directly inside the one before.
        loops: Vec<LoopId>,
    },
    /// Runs a loop's iterations on a grid or block axis.
    Bind {
        /// The loop bound.
        loop_: LoopId,
        /// The axis.
        axis: ThreadAxis,
    },
    /// Unrolls a loop fully.
    Unroll {
        /// The loop unrolled.
        loop_: LoopId,
    },
    /// Runs a loop's iterations as one vector operation.
    Vectorize {
        /// The loop vectorized.
        loop_: LoopId,
    },
    /// Computes the tile the innermost loops `m`, `n` and `k` iterate with
    /// one `mma` per warp, as TVM's `tensorize` replaces a loop nest with
    /// an intrinsic. The block's `threadIdx.x` becomes the warp's 32 lanes.
    Tensorize {
        /// The tile's rows.
        m: LoopId,
        /// The tile's columns.
        n: LoopId,
        /// The tile's depth, a reduction loop.
        k: LoopId,
        /// The `mma` the tile becomes.
        instruction: MmaInstruction,
    },
    /// Stages the tile of an input that each iteration of a serial loop
    /// reads in shared memory, as TVM's `cache_read` with `compute_at`.
    CacheRead {
        /// The input staged.
        tensor: TensorParamId,
        /// The loop whose every iteration fills the tile.
        at: LoopId,
    },
    /// Holds the elements of an input that each thread reads in one
    /// iteration of a loop in its registers, as TVM's `cache_read` to
    /// `"local"` with `compute_at`: each iteration first copies them, by
    /// vector loads where they lie adjacent and aligned, from the input's
    /// shared tile, as CUTLASS's SIMT warp iterators load a thread's
    /// fragment, or from the input itself if it is not staged, held then as
    /// what they are read as (D179).
    CacheLocal {
        /// The input.
        tensor: TensorParamId,
        /// The loop whose every iteration copies them.
        at: LoopId,
    },
    /// Makes an input's staged tile a box in the definition's iteration
    /// space rather than the input's, as MetaSchedule's `ReIndex` stages a
    /// read: each coordinate of the tile is a group of axes fused
    /// row-major, outermost first. Grouping a convolution's output
    /// positions and its taps stages its input as a matrix, the left
    /// operand of an implicit GEMM, which no box of the input is. Applied
    /// before the groups' loops are fused and split, as MetaSchedule
    /// reindexes before tiling, each coordinate stays affine in the loops.
    Reindex {
        /// The input, staged before validation.
        tensor: TensorParamId,
        /// The tile's coordinates, outermost first, each a group of axes.
        groups: Vec<Vec<IterVarId>>,
    },
    /// Places the bytes of an input's staged tile by an XOR swizzle, as
    /// CUTLASS's shared-memory layouts do, so the rows an `ldmatrix` or a
    /// copy touches at once fall in different banks.
    Swizzle {
        /// The staged input.
        tensor: TensorParamId,
        /// The swizzle.
        swizzle: Swizzle,
    },
    /// Follows each row of an input's staged tile, along its last
    /// coordinate, with unused elements, as CUTLASS's SIMT mainloops pad
    /// the tile of an operand they transpose: a fill writing down a column
    /// then puts consecutive rows in different banks, and reads along a
    /// row stay a constant offset apart, which a swizzle's are not.
    PadRows {
        /// The staged input.
        tensor: TensorParamId,
        /// The elements after each row.
        padding: RowPadding,
    },
    /// Makes an input's staged tile of 4- or 8-bit integers hold what each
    /// is read as (`ComputeDef::widened_read`), such as a weight times its
    /// block's scale, computed as the tile is filled, so an `mma`, whose
    /// multiplicands are of one type, multiplies them.
    Widen {
        /// The staged input.
        tensor: TensorParamId,
    },
    /// Fills the tiles staged at a serial loop `stages - 1` iterations
    /// ahead, as CUTLASS's multistage mainloop does: shared memory holds
    /// `stages` iterations' tiles, and an iteration computes on its own
    /// while the next ones' copies are in flight.
    Pipeline {
        /// The loop the tiles are staged at.
        loop_: LoopId,
        /// The iterations' tiles held at once.
        stages: StageCount,
    },
    /// Writes a tensorized product's output through shared memory, as
    /// CUTLASS's epilogue and TVM's `cache_write` to `"shared"` do: the
    /// block's threads store runs of adjacent elements (D151).
    StageOutput,
}
