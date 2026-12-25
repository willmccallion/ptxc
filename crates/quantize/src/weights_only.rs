//! Models whose weight matrices are in int8 or int4, each read back into the
//! model's own float type by a `DequantizeLinear`: weights-only ones, where
//! nothing the model computes is quantized, and ones that quantize what those
//! matrices multiply too.

use crate::added::Added;
use crate::error::QuantizeError;
use crate::error_factor::ErrorFactor;
use crate::external::embed_external;
use crate::gptq;
use crate::moments::InputMoments;
use crate::qdq::read_initializer;
use crate::smooth_quant::InputGrids;
use crate::weight_matrices::{MatrixReaders, Product, WeightMatrix, weight_matrices};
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
    with_matrices_quantized(model, model_dir, |added, matrix, weights| {
        let dtype = weights.dtype();
        let (weights, params) = on_grids(weights, matrix, grids)?;
        check_opset(model, dtype, params.dtype())?;
        added.add_weights(&matrix.name, (&weights, dtype), &params)
    })
}

/// `model` with its matrices in int8, as [`WeightGrids::Int8`] has them, and
/// what they multiply in int8 too where `grids` has a grid for it.
///
/// Those products' weights are balanced for their inputs' grids. Constants
/// kept in files in `model_dir` are read into the model.
pub fn smoothed_model(
    model: &ModelProto,
    grids: &InputGrids,
    model_dir: Option<&Path>,
) -> Result<ModelProto, QuantizeError> {
    with_matrices_quantized(model, model_dir, |added, matrix, weights| {
        let dtype = weights.dtype();
        check_opset(model, dtype, QuantDType::I8)?;
        let Some(grid) = matrix.only_input().and_then(|value| grids.get(value)) else {
            let params = int8_grids(&weights, matrix, dtype)?;
            return added.add_weights(&matrix.name, (&weights, dtype), &params);
        };
        let weights = grid.smoothed(&weights, matrix)?;
        let params = int8_grids(&weights, matrix, dtype)?;
        added.add_weights(&matrix.name, (&weights, dtype), &params)?;
        matrix
            .products()
            .iter()
            .try_for_each(|product| added.add_smoothed_input(product, grid, dtype))
    })
}

/// `model` with what `quantize` adds for each of its weight matrices.
fn with_matrices_quantized(
    model: &ModelProto,
    model_dir: Option<&Path>,
    mut quantize: impl FnMut(&mut Added, &WeightMatrix, HostTensor) -> Result<(), QuantizeError>,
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
        quantize(&mut added, matrix, read_initializer(graph, &matrix.name, model_dir)?)?;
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
    let (WeightGrids::Int4(moments), MatrixReaders::Products(products)) = (grids, &matrix.readers)
    else {
        let params = int8_grids(&weights, matrix, weights.dtype())?;
        return Ok((weights, params));
    };
    let axis = matrix.inputs_axis();
    let inputs = weights.shape().dim(axis).ok_or(QuantizeError::Axis(axis))?;
    let factor = ErrorFactor::of(&moments_of(products, inputs, moments)?)?;
    gptq::rounded(&weights, matrix, &factor)
}

/// The int8 grids of `weights`, one for each output channel of `matrix`,
/// their scales ones that `dtype` holds.
fn int8_grids(
    weights: &HostTensor,
    matrix: &WeightMatrix,
    dtype: DType,
) -> Result<QuantParams, QuantizeError> {
    channel_grids(&channel_scales(weights, matrix.axis, dtype)?, matrix.axis)
}

/// The moments together of the values `products` multiply by a matrix of
/// `inputs`.
fn moments_of(
    products: &[Product],
    inputs: Dim,
    moments: &HashMap<ValueName, InputMoments>,
) -> Result<InputMoments, QuantizeError> {
    let mut together = InputMoments::none(inputs)?;
    for Product { input, .. } in products {
        let unseen = || QuantizeError::UnseenInputs(input.clone());
        together.add(moments.get(input).ok_or_else(unseen)?)?;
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
