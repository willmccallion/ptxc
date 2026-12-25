//! Weights rounded to int4 by GPTQ (Frantar et al., 2022): one input at a
//! time, each rounding's error made up for by the weights still to round,
//! as far as the inputs seen on calibration data go together.

use crate::block_rounding::{BlockPlace, BlockRounding, make_up_for};
use crate::error::QuantizeError;
use crate::error_factor::ErrorFactor;
use crate::weight_matrices::{ROWS, WeightMatrix};
use crate::weights::{floats, floats_as};
use ptxc_core::{
    Affine, Axis, BlockMaps, BlockSize, DType, Granularity, HostTensor, QuantDType, QuantParams,
    Scale, ZeroPoint,
};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::thread;

/// The inputs that share a scale, as llama.cpp's `Q4_0` has them.
const BLOCK: usize = 32;
const BLOCK_SIZE: BlockSize = BlockSize::new(BLOCK as u64).unwrap();

/// The `weights` of `matrix` moved onto int4 grids, and the grids: a scale
/// for each block of inputs of each output channel. `factor` is of the
/// inputs the matrix multiplies.
pub(crate) fn rounded(
    weights: &HostTensor,
    matrix: &WeightMatrix,
    factor: &ErrorFactor,
) -> Result<(HostTensor, QuantParams), QuantizeError> {
    let inputs = factor.inputs();
    let blocks = inputs.div_ceil(BLOCK);
    let values = floats(weights)?;
    let channels = values.len() / inputs;
    let is_channel_a_row = matrix.axis == ROWS;
    let mut rows = if is_channel_a_row { values } else { transposed(&values, channels) };
    let mut scales = vec![0.0; channels * blocks];
    round_channels(&mut rows, &mut scales, factor, weights.dtype());
    if !is_channel_a_row {
        rows = transposed(&rows, inputs);
        scales = transposed(&scales, blocks);
    }
    let rounded = HostTensor::new(weights.shape().clone(), floats_as(weights.dtype(), rows)?)?;
    Ok((rounded, block_grids(&scales, matrix.inputs_axis())?))
}

/// Int4 grids of `scales`, one for each [`BLOCK`] of weights along `axis`.
fn block_grids(scales: &[f32], axis: Axis) -> Result<QuantParams, QuantizeError> {
    let on_scale =
        |&scale: &f32| Affine { scale: Scale::new(scale), zero_point: ZeroPoint::new(0) };
    let maps = scales.iter().map(on_scale).collect();
    let blocks = BlockMaps { axis, block: BLOCK_SIZE, maps };
    Ok(QuantParams::new(QuantDType::I4, Granularity::PerBlock(Arc::new(blocks)))?)
}

/// Rounds `rows`, the weights of an output channel each, and writes each
/// one's `scales`, on as many threads as the machine runs at once.
fn round_channels(rows: &mut [f32], scales: &mut [f32], factor: &ErrorFactor, dtype: DType) {
    let inputs = factor.inputs();
    let blocks = inputs.div_ceil(BLOCK);
    let mut channels: Vec<_> = rows.chunks_mut(inputs).zip(scales.chunks_mut(blocks)).collect();
    let threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let share = channels.len().div_ceil(threads);
    thread::scope(|scope| {
        for channels in channels.chunks_mut(share) {
            let _ = scope.spawn(move || {
                for (row, scales) in channels {
                    round_channel(row, scales, factor, dtype);
                }
            });
        }
    });
}

/// Rounds one output channel's `weights`, a block at a time.
fn round_channel(weights: &mut [f32], scales: &mut [f32], factor: &ErrorFactor, dtype: DType) {
    let mut targets = weights.to_vec();
    for (block, (weights, scale)) in weights.chunks_mut(BLOCK).zip(scales).enumerate() {
        let start = block * BLOCK;
        let (reached, ahead) = targets.split_at_mut(start + weights.len());
        let rounding =
            BlockRounding::best(weights, &reached[start..], BlockPlace { factor, start }, dtype);
        for (offset, (weight, rounded)) in weights.iter_mut().zip(rounding.values).enumerate() {
            let moves = &factor.moves(start + offset)[reached.len()..];
            make_up_for(*weight - rounded, moves, ahead);
            *weight = rounded;
        }
        *scale = rounding.scale;
    }
}

/// A row-major matrix of `columns` with its rows and columns swapped.
fn transposed(matrix: &[f32], columns: usize) -> Vec<f32> {
    (0..columns).flat_map(|column| matrix.iter().skip(column).step_by(columns).copied()).collect()
}
