//! Which rows of its operands each op needs to compute some rows of its
//! output.

use ptxc_core::{Axis, Dim, Granularity, QuantParams, Rank, Shape, ShapeError};
use ptxc_graph::{Op, TensorType};

/// Some of the positions along an axis.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Rows {
    /// Every token the run reads.
    Chunk,
    /// The one the output is wanted after.
    Last,
}

/// How much of a value something reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Part {
    /// All of it.
    Whole,
    /// Its `rows` along `axis`, whose extent is the context's.
    Rows {
        /// The axis the positions run along.
        axis: Axis,
        /// Which of them.
        rows: Rows,
    },
}

/// How an op reads an operand to compute each row of its output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Reads {
    /// All of it for every row.
    Whole,
    /// The same row, along this axis of the operand.
    Along(Axis),
}

impl Reads {
    /// The part of the operand that the output's `rows` need.
    pub(super) const fn part(self, rows: Rows) -> Part {
        match self {
            Self::Whole => Part::Whole,
            Self::Along(axis) => Part::Rows { axis, rows },
        }
    }
}

/// How `op` reads each operand to compute one row along `axis` of its
/// `output`; `None` if a row needs other rows, or the op is not one known
/// not to. An axis given has more than one row.
pub(super) fn reads(
    op: &Op,
    operands: &[&TensorType],
    (output, axis): (&Shape, Axis),
) -> Option<Vec<Reads>> {
    let shapes: Vec<&Shape> = operands.iter().map(|operand| operand.shape()).collect();
    let aligned = |shape: &Shape| broadcast(shape, output.rank(), axis);
    let only = |axis: Axis| Some(vec![Reads::Along(axis)]);
    match op {
        Op::Unary(_)
        | Op::Binary(_)
        | Op::Variadic(_)
        | Op::Where
        | Op::Cast(_)
        | Op::Activation(_)
        | Op::Clip
        | Op::PRelu
        | Op::Expand(_) => Some(shapes.into_iter().map(aligned).collect()),
        Op::Quantize(attrs) if !varies_along(attrs.params(), axis) => only(axis),
        Op::Dequantize(attrs) if !varies_along(&attrs.params, axis) => only(axis),
        Op::MatMul => product(&shapes, output.rank(), axis),
        Op::QMatMul(attrs) => {
            let reads = product(&shapes, output.rank(), axis)?;
            let has_one_grid = reads.iter().zip([&attrs.a, &attrs.b]).all(
                |(reads, params)| !matches!(*reads, Reads::Along(own) if varies_along(params, own)),
            );
            has_one_grid.then_some(reads)
        }
        Op::LayerNorm(attrs) => {
            let parameters = shapes.iter().skip(1).map(|_| Reads::Whole);
            let input = Reads::Along(axis);
            (axis < attrs.axis).then(|| std::iter::once(input).chain(parameters).collect())
        }
        Op::Softmax(attrs) if attrs.axis != axis => only(axis),
        Op::Split(attrs) if attrs.axis != axis => only(axis),
        Op::Slice(attrs) if attrs.axes.iter().all(|sliced| sliced.axis != axis) => only(axis),
        Op::Transpose(attrs) => only(*attrs.permutation.get(axis.index())?),
        Op::Reshape(target) => only(before_reshape(shapes.first()?, target, axis)?),
        Op::Concat(joined) if *joined != axis => {
            Some(shapes.iter().map(|_| Reads::Along(axis)).collect())
        }
        Op::Gather(selected) => Some(gather(&shapes, *selected, axis)?.to_vec()),
        _ => None,
    }
}

/// Whether elements at different positions along `axis` have maps of their
/// own in `params`.
fn varies_along(params: &QuantParams, axis: Axis) -> bool {
    match params.granularity() {
        Granularity::PerTensor(_) => false,
        Granularity::PerAxis { axis: varied, .. } => *varied == axis,
        Granularity::PerBlock(_) => true,
    }
}

/// How an operand of `shape`, broadcast over `rank` axes, is read for a row
/// along `axis` of the result.
fn broadcast(shape: &Shape, rank: Rank, axis: Axis) -> Reads {
    let added = rank.get().saturating_sub(shape.rank().get());
    let Some(own) = axis.index().checked_sub(added).map(Axis::new) else { return Reads::Whole };
    if shape.dim(own) == Some(Dim::new(1)) { Reads::Whole } else { Reads::Along(own) }
}

/// A product's row of the left operand and column of the right each make
/// one of its own; both share its batch axes.
fn product(shapes: &[&Shape], rank: Rank, axis: Axis) -> Option<Vec<Reads>> {
    let &[lhs, rhs] = shapes else { return None };
    if lhs.rank().get() < 2 || rhs.rank().get() < 2 {
        return None;
    }
    let reads = match rank.get() - axis.index() {
        1 => [Reads::Whole, broadcast(rhs, rank, axis)],
        2 => [broadcast(lhs, rank, axis), Reads::Whole],
        _ => [lhs, rhs].map(|shape| broadcast(shape, rank, axis)),
    };
    Some(reads.to_vec())
}

/// The indices' axes take the place of `selected` among the data's.
fn gather(shapes: &[&Shape], selected: Axis, axis: Axis) -> Option<[Reads; 2]> {
    let indices = shapes.get(1)?.rank().get();
    let (selected, axis) = (selected.index(), axis.index());
    let along = |axis: usize| Reads::Along(Axis::new(axis));
    Some(if axis < selected {
        [along(axis), Reads::Whole]
    } else if axis < selected + indices {
        [Reads::Whole, along(axis - selected)]
    } else {
        [along(axis + 1 - indices), Reads::Whole]
    })
}

/// The axis of `from` that a reshape to `to` keeps as `axis`: as long, with
/// as many elements before it.
fn before_reshape(from: &Shape, to: &Shape, axis: Axis) -> Option<Axis> {
    let place = |shape: &Shape, axis: Axis| {
        let before: u64 = shape.dims()[..axis.index()].iter().map(|dim| dim.get()).product();
        (before, shape.dim(axis))
    };
    from.rank().axes().find(|&own| place(from, own) == place(to, axis))
}

/// `op` with `count` rows along `axis` of its `output`, where it names
/// their number.
pub(super) fn with_rows(
    op: &Op,
    (output, axis): (&Shape, Axis),
    count: Dim,
) -> Result<Op, ShapeError> {
    Ok(match op {
        Op::Reshape(_) => Op::Reshape(with_extent(output, axis, count)?),
        // An expansion's target may leave out axes its operand has.
        Op::Expand(_) => Op::Expand(with_extent(output, axis, count)?),
        other => other.clone(),
    })
}

/// `shape` with `axis` of `extent`.
pub(super) fn with_extent(shape: &Shape, axis: Axis, extent: Dim) -> Result<Shape, ShapeError> {
    let resized = |(own, &dim)| if own == axis { extent } else { dim };
    Shape::new(shape.rank().axes().zip(shape.dims()).map(resized).collect())
}

#[cfg(test)]
mod tests;
