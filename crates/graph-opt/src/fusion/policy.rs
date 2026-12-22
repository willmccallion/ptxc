//! Which ops may fuse with which (D82).

use ptxc_core::{Axis, ByteSize, DType, Idx, Rank};
use ptxc_graph::{Op, OperandIndex};

/// What an op is to fusion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Role {
    /// It reduces or multiplies, so a group holds at most one: products,
    /// convolutions, windows, reductions and normalisations.
    Anchor(Anchor),
    /// Each output element reads its operands at that element, broadcast:
    /// it fuses as an epilogue, or into the reads of its consumers.
    Elementwise,
    /// It moves elements without arithmetic; fused only into the reads of
    /// its consumers, where it costs nothing.
    Transpose,
    /// It reads a region of its input or the same elements under a new
    /// shape: fused only into attention's reads and the movement reading
    /// it, so attention reads its operands where a product wrote them.
    Movement,
    /// It stays a group of its own: gathers, which read loaded indices,
    /// views, the other data movement, and ops of several outputs.
    Apart,
}

/// The kind of op a group is built around.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Anchor {
    /// A matrix product: its operands must stay plain reads to be tiled.
    Product,
    /// A convolution or a pooling window: it reads its input padded.
    Window,
    /// A reduction or normalisation, or attention.
    Reduction,
}

/// `op`'s role in fusion.
pub(super) const fn role(op: &Op) -> Role {
    match op {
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
        Op::Reshape(_) | Op::Slice(_) | Op::Split(_) => Role::Movement,
        Op::Expand(_)
        | Op::Tile(_)
        | Op::Concat(_)
        | Op::Pad(_)
        | Op::Trilu(_)
        | Op::Gather(_)
        | Op::GatherElements(_)
        | Op::GatherNd(_)
        | Op::Resize(_) => Role::Apart,
    }
}

/// Whether a group of ops with these `roles`, no anchor among them, may be
/// inlined into the reads of `reader`.
pub(super) fn takes_into_reads(reader: &Op, roles: &[Role]) -> bool {
    let all_movement = roles.iter().all(|&role| role == Role::Movement);
    match role(reader) {
        Role::Anchor(Anchor::Product) => roles.iter().all(|&role| role == Role::Transpose),
        Role::Anchor(Anchor::Window) | Role::Apart => false,
        Role::Movement => all_movement,
        Role::Anchor(Anchor::Reduction) | Role::Elementwise | Role::Transpose => {
            if matches!(reader, Op::Attention(_)) {
                all_movement
            } else {
                !roles.contains(&Role::Movement)
            }
        }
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
    let eight_bit = dtype.element_size() == ByteSize::new(1);
    let strided = depth.written == DepthStride::Innermost && depth.folded == DepthStride::Strided;
    !(eight_bit && strided)
}
