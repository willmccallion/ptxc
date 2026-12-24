//! `TensorScatter`: a cache with an update written along its sequence axis.

use crate::error::{InterpError, Malformed};
use crate::extents::Extents;
use crate::movement::{join, take};
use crate::numeric::{ints, signed};
use ptxc_core::{HostTensor, TensorData};
use ptxc_graph::{ScatterMode, TensorScatterAttrs};

/// The cache's elements, each one the update writes replaced by the
/// update's.
pub(super) fn tensor_scatter(
    attrs: TensorScatterAttrs,
    operands: &[&HostTensor],
) -> Result<TensorData, InterpError> {
    let [cache, update, starts] = operands else { return Err(Malformed::Operands.into()) };
    let (extents, written) = (Extents::of(cache.shape())?, Extents::of(update.shape())?);
    let starts = ints(starts.data())?;
    let axis = attrs.axis.index();
    let mut positions: Vec<usize> = (0..extents.count()).collect();
    for (flat, mut index) in written.indices().enumerate() {
        index[axis] = target(attrs.mode, starts[index[0]], index[axis], extents.dims()[axis])?;
        positions[extents.offset(&index)] = extents.count() + flat;
    }
    Ok(take(&join(&[cache.data(), update.data()])?, &positions))
}

/// Where the update's element at `offset` goes along an axis of `extent`,
/// the update starting at `start`.
fn target(
    mode: ScatterMode,
    start: i64,
    offset: usize,
    extent: usize,
) -> Result<usize, InterpError> {
    let place = i128::from(start) + signed(offset);
    let place = match mode {
        ScatterMode::Linear => place,
        ScatterMode::Circular => place.rem_euclid(signed(extent)),
    };
    usize::try_from(place)
        .ok()
        .filter(|&place| place < extent)
        .ok_or(InterpError::IndexOutOfRange { index: start, extent })
}
