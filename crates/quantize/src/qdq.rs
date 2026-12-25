//! The QDQ model: the source model with a `QuantizeLinear` and
//! `DequantizeLinear` pair on each quantized tensor, every reader of it
//! reading the dequantized values, as ONNX Runtime's QDQ quantizer writes
//! one, so every ONNX runtime reads it.

use crate::added::Added;
use crate::bias::raise_for_bias;
use crate::error::QuantizeError;
use crate::external::embed_external;
use crate::sites::{BiasSite, Sites, initializer};
use crate::threshold::Threshold;
use crate::weights::{channel_grids, channel_scales};
use ptxc_core::{HostTensor, Scale, TensorData};
use ptxc_graph::ValueName;
use ptxc_onnx::tensor_from_proto;
use ptxc_onnx_proto::{GraphProto, ModelProto};
use std::collections::HashMap;
use std::path::Path;

/// Each calibrated activation's threshold, by name.
pub type Thresholds = HashMap<ValueName, Threshold>;

/// `model` with its `sites` quantized: activations per tensor on their
/// `thresholds`, weights per channel. Constants kept in files in `model_dir`
/// are read into the model.
pub fn quantized_model(
    model: &ModelProto,
    sites: &Sites,
    thresholds: &Thresholds,
    model_dir: Option<&Path>,
) -> Result<ModelProto, QuantizeError> {
    let mut quantized = model.clone();
    let graph = quantized.graph.as_mut().ok_or(QuantizeError::NoGraph)?;
    let mut added = Added::default();
    for site in sites.weights() {
        let weights = read_initializer(graph, &site.name, model_dir)?;
        let mut scales = channel_scales(&weights, site.axis, weights.dtype())?;
        if let Some(bias) = &site.bias {
            let values = read_initializer(graph, &bias.name, model_dir)?;
            fit_bias(&mut scales, bias, &values, thresholds)?;
        }
        let params = channel_grids(&scales, site.axis)?;
        added.add_weights(&site.name, (&weights, weights.dtype()), &params)?;
    }
    for name in sites.activations() {
        added.add_activation(graph, name, activation_scale(thresholds, name)?)?;
    }
    added.apply(graph)?;
    embed_external(graph, model_dir)?;
    Ok(quantized)
}

/// The scale an activation is quantized with.
fn activation_scale(thresholds: &Thresholds, name: &ValueName) -> Result<Scale, QuantizeError> {
    let threshold =
        thresholds.get(name).ok_or_else(|| QuantizeError::Uncalibrated(name.clone()))?;
    Ok(threshold.int8_scale())
}

/// Raises weights' `scales` until each holds its element of `bias`, whose
/// values are `values`.
fn fit_bias(
    scales: &mut [Scale],
    bias: &BiasSite,
    values: &HostTensor,
    thresholds: &Thresholds,
) -> Result<(), QuantizeError> {
    let TensorData::F32(values) = values.data() else {
        return Err(QuantizeError::NotFloat(values.dtype()));
    };
    raise_for_bias(scales, activation_scale(thresholds, &bias.input)?, values);
    Ok(())
}

/// The constant `name` of `graph`, read from `model_dir` if external.
pub(crate) fn read_initializer(
    graph: &GraphProto,
    name: &ValueName,
    model_dir: Option<&Path>,
) -> Result<HostTensor, QuantizeError> {
    let proto = initializer(graph, name.as_str())
        .ok_or_else(|| QuantizeError::MissingInitializer(name.clone()))?;
    Ok(tensor_from_proto(proto, model_dir)?)
}
