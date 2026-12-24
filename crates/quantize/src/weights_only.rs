//! A weights-only model: its matrices in int8, each read back into the
//! model's own float type by a `DequantizeLinear`, everything else as it
//! was. Nothing the model computes is quantized, so nothing is calibrated.

use crate::added::Added;
use crate::error::QuantizeError;
use crate::external::embed_external;
use crate::qdq::read_initializer;
use crate::weight_matrices::weight_matrices;
use crate::weights::{channel_grids, channel_scales};
use ptxc_core::DType;
use ptxc_onnx_proto::{GraphProto, ModelProto};
use std::path::Path;

/// The first opset whose `DequantizeLinear` takes a scale for each channel.
const PER_CHANNEL_OPSET: i64 = 13;

/// The first opset whose `DequantizeLinear` gives f16 and bf16.
const HALF_PRECISION_OPSET: i64 = 19;

/// `model` with every matrix its `MatMul`s multiply and every embedding
/// table quantized to int8, a scale for each output channel or row.
/// Constants kept in files in `model_dir` are read into the model.
// NOTE: GPTQ and AWQ leave the embedding and the output layer in float.
// Writing a token reads the whole output layer, a quarter of a small
// model's weights, so ptxc quantizes both, as llama.cpp's Q8_0 does.
pub fn weights_only_model(
    model: &ModelProto,
    model_dir: Option<&Path>,
) -> Result<ModelProto, QuantizeError> {
    let mut quantized = model.clone();
    let graph = quantized.graph.as_mut().ok_or(QuantizeError::NoGraph)?;
    check_flat(graph)?;
    let matrices = weight_matrices(graph);
    if matrices.is_empty() {
        return Err(QuantizeError::NoMatrices);
    }
    let mut added = Added::default();
    for matrix in &matrices {
        let weights = read_initializer(graph, &matrix.name, model_dir)?;
        check_opset(model, weights.dtype())?;
        let params = channel_grids(&channel_scales(&weights, matrix.axis)?, matrix.axis)?;
        added.add_weights(&matrix.name, &weights, &params)?;
    }
    added.apply(graph)?;
    embed_external(graph, model_dir)?;
    Ok(quantized)
}

/// Fails if a node of `graph` has graphs of its own, which may read the
/// weights by name.
fn check_flat(graph: &GraphProto) -> Result<(), QuantizeError> {
    let nests = graph.node.iter().find(|node| {
        node.attribute.iter().any(|attribute| attribute.g.is_some() || !attribute.graphs.is_empty())
    });
    nests.map_or(Ok(()), |node| {
        Err(QuantizeError::NestedGraph(node.op_type.clone().unwrap_or_default()))
    })
}

/// Fails if `model`'s opset has no per-channel `DequantizeLinear` that
/// gives `dtype`.
fn check_opset(model: &ModelProto, dtype: DType) -> Result<(), QuantizeError> {
    let needed = if dtype == DType::F32 { PER_CHANNEL_OPSET } else { HALF_PRECISION_OPSET };
    let is_onnx = |domain: Option<&str>| matches!(domain, None | Some("" | "ai.onnx"));
    let opset = model
        .opset_import
        .iter()
        .find(|opset| is_onnx(opset.domain.as_deref()))
        .and_then(|opset| opset.version)
        .unwrap_or_default();
    if opset < needed { Err(QuantizeError::Opset { opset, needed, dtype }) } else { Ok(()) }
}
