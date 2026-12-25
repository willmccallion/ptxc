//! A dequantization's scales as a constant of their own.

use super::quantized::dequantized_params;
use ptxc_core::float::{Bf16, F16};
use ptxc_core::{Affine, Axis, DType, Dim, Granularity, HostTensor, Shape, TensorData, ZeroPoint};
use ptxc_graph::{Graph, ValueId};

/// The axis of a dequantized value its scales vary along, and so the shape
/// that broadcasts them against what reads the value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ScaledAxis {
    /// The first, each row on its own scale: `[N, 1, ..., 1]`.
    First,
    /// The last, or none: `[N]`, or a scalar.
    Last,
}

/// The scales of the dequantization giving `dequantized`, in its type;
/// `None` if they vary along another axis than `along` or by block, a zero point is not
/// zero, or the type rounds a scale.
pub(super) fn scales(graph: &Graph, dequantized: ValueId, along: ScaledAxis) -> Option<HostTensor> {
    let ty = graph.value(dequantized).ty();
    let rank = ty.shape().dims().len();
    let (maps, shape) = match (dequantized_params(graph, dequantized)?.granularity(), along) {
        (Granularity::PerTensor(map), ScaledAxis::Last) => {
            (std::slice::from_ref(map), Shape::scalar())
        }
        (Granularity::PerTensor(_), ScaledAxis::First) | (Granularity::PerBlock(_), _) => {
            return None;
        }
        (Granularity::PerAxis { axis, maps }, along) => {
            (maps.as_slice(), broadcast_shape(*axis, rank, along, maps.len())?)
        }
    };
    let is_exact =
        |map: &Affine| map.zero_point == ZeroPoint::new(0) && holds(ty.dtype(), map.scale.get());
    if !maps.iter().all(is_exact) {
        return None;
    }
    let scales = maps.iter().map(|map| map.scale.get()).collect();
    HostTensor::new(shape, TensorData::rounded(ty.dtype(), scales)?).ok()
}

/// The shape of `count` scales varying along `axis` of a value of `rank`
/// axes, if that is the axis `along` names.
fn broadcast_shape(axis: Axis, rank: usize, along: ScaledAxis, count: usize) -> Option<Shape> {
    let count = Dim::new(u64::try_from(count).ok()?);
    match along {
        ScaledAxis::Last => (axis.index() + 1 == rank).then(|| Shape::vector(count)),
        ScaledAxis::First if axis.index() == 0 => {
            let ones = std::iter::repeat_n(Dim::new(1), rank - 1);
            Shape::new(std::iter::once(count).chain(ones).collect()).ok()
        }
        ScaledAxis::First => None,
    }
}

/// Whether the float type `dtype` holds `scale` exactly.
fn holds(dtype: DType, scale: f32) -> bool {
    let held = match dtype {
        DType::F16 => F16::from_f32(scale).to_f32(),
        DType::Bf16 => Bf16::from_f32(scale).to_f32(),
        _ => scale,
    };
    held.to_bits() == scale.to_bits()
}
