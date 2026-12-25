//! A weights-only model: its matrices in int8 or int4, each read back into
//! the model's own float type by a `DequantizeLinear`, everything else as it
//! was. Nothing the model computes is quantized.

use crate::added::Added;
use crate::error::QuantizeError;
use crate::error_factor::ErrorFactor;
use crate::external::embed_external;
use crate::gptq;
use crate::moments::InputMoments;
use crate::qdq::read_initializer;
use crate::weight_matrices::{MatrixReaders, WeightMatrix, weight_matrices};
use crate::weights::{channel_grids, channel_scales};
use ptxc_core::{DType, Dim, HostTensor, QuantDType, QuantParams};
use ptxc_graph::ValueName;
use ptxc_onnx_proto::{GraphProto, ModelProto};
use std::collections::HashMap;
use std::path::Path;

/// The first opset whose `DequantizeLinear` takes a scale for each channel.
const PER_CHANNEL_OPSET: i64 = 13;

/// The first opset whose `DequantizeLinear` gives f16 and bf16.
const HALF_PRECISION_OPSET: i64 = 19;

/// The first opset whose `DequantizeLinear` reads int4 and takes a scale
/// for each block.
const INT4_OPSET: i64 = 21;

/// The grids a weights-only model holds its matrices on.
#[derive(Clone, Copy, Debug)]
pub enum WeightGrids<'m> {
    /// Int8, a scale for each output channel of a product and each row of an
    /// embedding.
    Int8,
    /// Int4, a scale for each 32 inputs of an output channel, rounded by
    /// GPTQ for the moments of the values each matrix multiplies, by those
    /// values' names. Embeddings, and products that share their tables, are
    /// in int8.
    Int4(&'m HashMap<ValueName, InputMoments>),
}

/// `model` with every matrix its `MatMul`s multiply and every embedding
/// table quantized on `grids`. Constants kept in files in `model_dir` are
/// read into the model.
// NOTE: GPTQ and AWQ leave the embedding and the output layer in float.
// Writing a token reads the whole output layer, a quarter of a small
// model's weights, so ptxc quantizes both, as llama.cpp's Q8_0 does.
pub fn weights_only_model(
    model: &ModelProto,
    grids: WeightGrids<'_>,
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
        let (weights, params) = on_grids(weights, matrix, grids)?;
        check_opset(model, weights.dtype(), params.dtype())?;
        added.add_weights(&matrix.name, &weights, &params)?;
    }
    added.apply(graph)?;
    embed_external(graph, model_dir)?;
    Ok(quantized)
}

/// The grids for `matrix`, and its `weights` as they are to be rounded onto
/// them.
fn on_grids(
    weights: HostTensor,
    matrix: &WeightMatrix,
    grids: WeightGrids<'_>,
) -> Result<(HostTensor, QuantParams), QuantizeError> {
    let (WeightGrids::Int4(moments), MatrixReaders::Products(multiplied)) =
        (grids, &matrix.readers)
    else {
        let params = channel_grids(&channel_scales(&weights, matrix.axis)?, matrix.axis)?;
        return Ok((weights, params));
    };
    let axis = matrix.inputs_axis();
    let inputs = weights.shape().dim(axis).ok_or(QuantizeError::Axis(axis))?;
    let factor = ErrorFactor::of(&moments_of(multiplied, inputs, moments)?)?;
    gptq::rounded(&weights, matrix, &factor)
}

/// The moments together of the values `multiplied` by a matrix of
/// `inputs`.
fn moments_of(
    multiplied: &[ValueName],
    inputs: Dim,
    moments: &HashMap<ValueName, InputMoments>,
) -> Result<InputMoments, QuantizeError> {
    let mut together = InputMoments::none(inputs)?;
    for value in multiplied {
        let unseen = || QuantizeError::UnseenInputs(value.clone());
        together.add(moments.get(value).ok_or_else(unseen)?)?;
    }
    Ok(together)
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

/// Fails if `model`'s opset has no `DequantizeLinear` that gives `weights`
/// from values on `grid`.
fn check_opset(model: &ModelProto, weights: DType, grid: QuantDType) -> Result<(), QuantizeError> {
    let needed = match (grid, weights) {
        (QuantDType::I4, _) => INT4_OPSET,
        (_, DType::F32) => PER_CHANNEL_OPSET,
        _ => HALF_PRECISION_OPSET,
    };
    let is_onnx = |domain: Option<&str>| matches!(domain, None | Some("" | "ai.onnx"));
    let opset = model
        .opset_import
        .iter()
        .find(|opset| is_onnx(opset.domain.as_deref()))
        .and_then(|opset| opset.version)
        .unwrap_or_default();
    if opset < needed {
        Err(QuantizeError::Opset { opset, needed, weights, grid: grid.dtype() })
    } else {
        Ok(())
    }
}
