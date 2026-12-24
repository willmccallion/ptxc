//! Constant weights quantized per output channel onto symmetric int8 grids,
//! as ONNX Runtime's `quantize_weight_per_channel` does with symmetric
//! weights: each channel's scale spans its largest magnitude.

use crate::error::QuantizeError;
use crate::threshold::Threshold;
use ptxc_core::float::Overflow;
use ptxc_core::{
    Affine, Axis, Granularity, HostTensor, QuantDType, QuantParams, Scale, TensorData, ZeroPoint,
};
use ptxc_graph::{Layout, Op, QuantizeAttrs, TensorType, TypeRule};
use ptxc_interp::evaluate_op;

/// The scale of each channel along `axis` of `weights`, f32: its largest
/// magnitude over 127.
pub(crate) fn channel_scales(
    weights: &HostTensor,
    axis: Axis,
) -> Result<Vec<Scale>, QuantizeError> {
    channel_magnitudes(weights, axis)?
        .into_iter()
        .map(|magnitude| {
            let threshold = Threshold::new(magnitude).ok_or(QuantizeError::NonFiniteWeights)?;
            Ok(threshold.int8_scale())
        })
        .collect()
}

/// The int8 grids of `scales`, one per channel along `axis`.
pub(crate) fn channel_grids(scales: &[Scale], axis: Axis) -> Result<QuantParams, QuantizeError> {
    let maps =
        scales.iter().map(|&scale| Affine { scale, zero_point: ZeroPoint::new(0) }).collect();
    Ok(QuantParams::new(QuantDType::I8, Granularity::PerAxis { axis, maps })?)
}

/// `weights` on `params`, each element rounded as ONNX's `QuantizeLinear`
/// rounds it.
pub(crate) fn quantize_on(
    weights: &HostTensor,
    params: &QuantParams,
) -> Result<HostTensor, QuantizeError> {
    let op = Op::Quantize(QuantizeAttrs::new(params.clone(), Overflow::Saturate));
    let ty = TensorType::new(weights.dtype(), weights.shape().clone(), Layout::RowMajor);
    let types = op.infer(&[&ty])?;
    let mut quantized = evaluate_op(&op, &[weights], &types.iter().collect::<Vec<_>>())?;
    quantized.pop().ok_or(QuantizeError::NoOutput)
}

/// The largest magnitude in each channel along `axis` of `weights`, f32.
fn channel_magnitudes(weights: &HostTensor, axis: Axis) -> Result<Vec<f32>, QuantizeError> {
    let TensorData::F32(values) = weights.data() else {
        return Err(QuantizeError::NotF32(weights.dtype()));
    };
    if !values.iter().all(|value| value.is_finite()) {
        return Err(QuantizeError::NonFiniteWeights);
    }
    let extents = weights
        .shape()
        .dims()
        .iter()
        .map(|dim| usize::try_from(dim.get()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| QuantizeError::TooLarge)?;
    let channels = *extents.get(axis.index()).ok_or(QuantizeError::Axis(axis))?;
    let inner: usize = extents[axis.index() + 1..].iter().product();
    let mut magnitudes = vec![0.0_f32; channels];
    // Row-major elements come in runs of `inner`, cycling through the channels.
    for (run, elements) in values.chunks(inner.max(1)).enumerate() {
        let largest = &mut magnitudes[run % channels];
        *largest = elements.iter().fold(*largest, |largest, value| largest.max(value.abs()));
    }
    Ok(magnitudes)
}
