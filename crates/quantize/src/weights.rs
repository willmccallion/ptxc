//! Constant weights quantized per output channel onto symmetric int8 grids,
//! as ONNX Runtime's `quantize_weight_per_channel` does with symmetric
//! weights: each channel's scale spans its largest magnitude.

use crate::error::QuantizeError;
use crate::threshold::Threshold;
use ptxc_core::float::{Bf16, F16, Overflow};
use ptxc_core::{
    Affine, Axis, DType, Granularity, HostTensor, QuantDType, QuantParams, Scale, TensorData,
    ZeroPoint,
};
use ptxc_graph::{Layout, Op, QuantizeAttrs, TensorType, TypeRule};
use ptxc_interp::evaluate_op;

/// The scale of each channel along `axis` of `weights`: its largest
/// magnitude over 127, which the weights' type holds exactly.
pub(crate) fn channel_scales(
    weights: &HostTensor,
    axis: Axis,
) -> Result<Vec<Scale>, QuantizeError> {
    channel_magnitudes(weights, axis)?
        .into_iter()
        .map(|magnitude| {
            let threshold = Threshold::new(magnitude).ok_or(QuantizeError::NonFiniteWeights)?;
            Ok(representable(threshold.int8_scale(), weights.dtype()))
        })
        .collect()
}

/// The least scale from `scale` up that `dtype` holds, so that no weight is
/// clipped and dequantizing in `dtype` rounds no scale.
pub(crate) fn representable(scale: Scale, dtype: DType) -> Scale {
    let wanted = scale.get();
    let nearest_or_next = |nearest: u16, widen: fn(u16) -> f32| {
        let rounded_down = widen(nearest) < wanted;
        widen(nearest + u16::from(rounded_down))
    };
    Scale::new(match dtype {
        DType::F16 => {
            nearest_or_next(F16::from_f32(wanted).to_bits(), |bits| F16::from_bits(bits).to_f32())
        }
        DType::Bf16 => {
            nearest_or_next(Bf16::from_f32(wanted).to_bits(), |bits| Bf16::from_bits(bits).to_f32())
        }
        _ => wanted,
    })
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

/// The elements of `weights`, if all are finite floats.
pub(crate) fn floats(weights: &HostTensor) -> Result<Vec<f32>, QuantizeError> {
    let floats: Vec<f32> = match weights.data() {
        TensorData::F32(values) => values.clone(),
        TensorData::F16(values) => values.iter().map(|value| value.to_f32()).collect(),
        TensorData::Bf16(values) => values.iter().map(|value| value.to_f32()).collect(),
        _ => return Err(QuantizeError::NotFloat(weights.dtype())),
    };
    if !floats.iter().all(|value| value.is_finite()) {
        return Err(QuantizeError::NonFiniteWeights);
    }
    Ok(floats)
}

/// `values` in the float type `dtype`, each rounded to the nearest it holds.
pub(crate) fn floats_as(dtype: DType, values: Vec<f32>) -> TensorData {
    match dtype {
        DType::F16 => TensorData::F16(values.into_iter().map(F16::from_f32).collect()),
        DType::Bf16 => TensorData::Bf16(values.into_iter().map(Bf16::from_f32).collect()),
        _ => TensorData::F32(values),
    }
}

/// The largest magnitude in each channel along `axis` of `weights`.
fn channel_magnitudes(weights: &HostTensor, axis: Axis) -> Result<Vec<f32>, QuantizeError> {
    let extents = weights
        .shape()
        .dims()
        .iter()
        .map(|dim| usize::try_from(dim.get()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| QuantizeError::TooLarge)?;
    let channels = *extents.get(axis.index()).ok_or(QuantizeError::Axis(axis))?;
    let inner: usize = extents[axis.index() + 1..].iter().product();
    let mut largest_of = vec![0.0_f32; channels];
    // Row-major elements come in runs of `inner`, cycling through the channels.
    for (run, elements) in floats(weights)?.chunks(inner.max(1)).enumerate() {
        let largest = &mut largest_of[run % channels];
        *largest = elements.iter().map(|value| value.abs()).fold(*largest, f32::max);
    }
    Ok(largest_of)
}
