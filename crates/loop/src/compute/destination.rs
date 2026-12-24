//! `Destination`: the larger tensor an output's elements are written into.

use crate::expr::ExprId;
use ptxc_core::{Axis, Shape};

/// A tensor larger than an output along one axis, holding the output from
/// an offset known only when the kernel runs.
///
/// The kernel stores the output's elements there and touches no other, as
/// XLA emits a `dynamic-update-slice` whose operand it updates in place.
// NOTE: XLA clamps the offset so the whole update lies inside; ptxc drops
// the elements that would fall outside, as its `TensorScatter` does.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Destination {
    /// Its shape: the spatial axes' extents but along `axis`.
    pub shape: Shape,
    /// The axis the output takes only part of.
    pub axis: Axis,
    /// Where along `axis` the output's first element goes, over the other
    /// spatial axes and loaded indices.
    pub start: ExprId,
}
