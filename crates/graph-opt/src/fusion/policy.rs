//! Which ops may fuse with which (D82).

use ptxc_core::{Axis, DType, Idx, Rank};
use ptxc_graph::{Node, Op, OperandIndex};

/// What an op is to fusion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Role {
    /// It reduces or multiplies, so a group holds at most one: products,
    /// convolutions, windows, reductions and normalisations.
    Anchor(Anchor),
    /// Each output element reads its operands at that element, broadcast:
    /// it fuses as an epilogue, or into the reads of its consumers.
    Elementwise,
    /// It reads integers of at most 8 bits as floats: fused as elementwise
    /// ops are, and into a product's reads, which then read the integers. A
    /// tile may hold them as the floats, 0 where they are (D172, D177).
    Widening,
    /// It moves elements without arithmetic; fused only into the reads of
    /// its consumers, where it costs nothing.
    Transpose,
    /// It reads the same elements under a new shape, or splits its input:
    /// fused only into attention's reads and the movement reading it, so
    /// attention reads its operands where a product wrote them.
    Movement,
    /// It reads a region of its input: fused as movement is, and into the
    /// reads of elementwise ops, which then read the input at an offset.
    Region,
    /// It joins two inputs: fused into the reads of elementwise ops, each
    /// element choosing which input it comes from.
    Join,
    /// It writes its update into a tensor kept between runs, storing the
    /// update's elements and no others: a loop over them, which takes in
    /// what computes them and is read by nothing in its group.
    Update,
    /// It stays a group of its own: gathers, which read loaded indices,
    /// views, the other data movement, and ops of several outputs.
    Apart,
}

impl Role {
    /// Whether the op reads its input at other elements than its own, so
    /// that what it reads is evaluated again for it.
    pub(super) const fn picks(self) -> bool {
        matches!(self, Self::Region | Self::Join)
    }
}

/// The kind of op a group is built around.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Anchor {
    /// A matrix product: its operands must stay plain reads, widened at
    /// most, to be tiled.
    Product,
    /// A convolution or a pooling window: it reads its input padded.
    Window,
    /// A reduction or normalisation, or attention.
    Reduction,
}

/// The most inputs a fused concatenation joins: each element evaluates
/// every input's read, as a kernel of its own does, but also whatever was
/// inlined into it.
const JOINED_INPUTS: usize = 2;

/// The most regions and joins one loop holds. Two that read a value apart
/// evaluate it twice, and each further pair doubles that, so an unbounded
/// chain of them would grow its kernel exponentially.
const MAX_PICKS: usize = 4;

/// `node`'s role in fusion, where it updates no state.
pub(super) const fn role(node: &Node) -> Role {
    match node.op() {
        Op::MatMul | Op::Gemm(_) | Op::MatMulInteger(_) | Op::QMatMul(_) => {
            Role::Anchor(Anchor::Product)
        }
        Op::Conv(_) | Op::QConv(_) | Op::Pool(_) => Role::Anchor(Anchor::Window),
        Op::GlobalPool(_)
        | Op::Reduce(_)
        | Op::ArgReduce(_)
        | Op::CumSum(_)
        | Op::Softmax(_)
        | Op::LayerNorm(_)
        | Op::InstanceNorm(_)
        | Op::Attention(_) => Role::Anchor(Anchor::Reduction),
        Op::Unary(_)
        | Op::Binary(_)
        | Op::Variadic(_)
        | Op::Where
        | Op::Cast(_)
        | Op::Activation(_)
        | Op::Clip
        | Op::PRelu
        | Op::BatchNorm(_)
        | Op::Quantize(_)
        | Op::Dequantize(_) => Role::Elementwise,
        Op::Transpose(_) => Role::Transpose,
        Op::Reshape(_) | Op::Split(_) => Role::Movement,
        Op::Slice(_) => Role::Region,
        Op::Concat(_) if node.operands().len() <= JOINED_INPUTS => Role::Join,
        Op::Expand(_)
        | Op::Tile(_)
        | Op::Concat(_)
        | Op::Pad(_)
        | Op::Trilu(_)
        | Op::Gather(_)
        | Op::GatherElements(_)
        | Op::GatherNd(_)
        | Op::TensorScatter(_)
        | Op::Resize(_) => Role::Apart,
    }
}

/// What the group taking a producer in is built around.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Host {
    /// No anchor: a loop over its output's elements, holding this many
    /// regions and joins.
    Loop { picks: usize },
    /// An `Attention`, which reads its operands through movement.
    Attention,
    /// Any other anchor, whose epilogue loads its other operands as whole
    /// vectors, so takes no region or join.
    Anchored,
}

impl Host {
    /// Whether a producer with `picks` regions and joins may be inlined
    /// into the reads of this group's elementwise ops.
    const fn picks_more(self, picks: usize) -> bool {
        match self {
            Self::Loop { picks: held } => picks == 0 || held + picks <= MAX_PICKS,
            Self::Attention | Self::Anchored => picks == 0,
        }
    }
}

/// Whether a group of ops with these `roles`, no anchor among them, may be
/// inlined into the reads of `reader`, a node of role `reader_role` in a
/// group built on `host`.
pub(super) fn takes_into_reads(
    (reader, reader_role): (&Node, Role),
    host: Host,
    roles: &[Role],
) -> bool {
    let only_moves = roles.iter().all(|role| matches!(role, Role::Movement | Role::Region));
    let picks = roles.iter().filter(|role| role.picks()).count();
    let reshapes = roles.contains(&Role::Movement);
    match reader_role {
        Role::Anchor(Anchor::Product) => {
            roles.iter().all(|role| matches!(role, Role::Transpose | Role::Widening))
        }
        Role::Anchor(Anchor::Window) | Role::Apart => false,
        Role::Anchor(Anchor::Reduction) if matches!(reader.op(), Op::Attention(_)) => only_moves,
        Role::Movement => only_moves,
        Role::Region if host == Host::Attention => only_moves,
        Role::Anchor(Anchor::Reduction)
        | Role::Region
        | Role::Join
        | Role::Elementwise
        | Role::Widening
        | Role::Update
        | Role::Transpose => !reshapes && host.picks_more(picks),
    }
}

/// Where an operand stores the axis a product sums it along.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum DepthStride {
    /// Innermost, so a fill copies runs along it.
    Innermost,
    /// Further out.
    Strided,
}

/// The axis along which a product shaped as `MatMul` sums its operand at
/// `position`, of `rank` axes; `None` for other ops. The products of 8-bit
/// operands, `MatMulInteger` and `QMatMul`, are all shaped so.
pub(super) fn depth_axis(op: &Op, position: OperandIndex, rank: Rank) -> Option<Axis> {
    if !matches!(op, Op::MatMul | Op::MatMulInteger(_) | Op::QMatMul(_)) {
        return None;
    }
    let last = rank.get().checked_sub(1)?;
    match position.index() {
        0 => Some(Axis::new(last)),
        1 => Some(Axis::new(last.saturating_sub(1))),
        _ => None,
    }
}

/// Where a transpose feeding a product stores the operand's depth, and
/// where its input stores it, which the product would read were the
/// transpose folded into it.
#[derive(Clone, Copy, Debug)]
pub(super) struct TransposedDepth {
    pub(super) written: DepthStride,
    pub(super) folded: DepthStride,
}

/// Whether a product may read its operand of `dtype` through a transpose:
/// everywhere but an 8-bit operand whose depth the transpose stores
/// innermost and the fold would stride (D94). Tensor cores load such an
/// operand's fragments a byte at a time, as `ldmatrix` transposes only
/// 16-bit elements on the GPUs ptxc targets.
pub(super) fn reads_through_transpose(dtype: DType, depth: TransposedDepth) -> bool {
    let eight_bit = dtype.bits() == DType::I8.bits();
    let strided = depth.written == DepthStride::Innermost && depth.folded == DepthStride::Strided;
    !(eight_bit && strided)
}
