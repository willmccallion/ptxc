//! Why a model cannot be quantized.

use ptxc_core::{Axis, DType, QuantError, TensorError};
use ptxc_graph::{TypeError, ValueName};
use ptxc_interp::InterpError;
use ptxc_onnx::{ExportError, ImportError};
use thiserror::Error;

/// A model, or a tensor of it, that cannot be quantized.
#[derive(Debug, Error)]
pub enum QuantizeError {
    /// A model without a graph.
    #[error("the model has no graph")]
    NoGraph,
    /// A product the quantizer has no recipe for.
    #[error("cannot quantize {node}: {reason}")]
    Product {
        /// The node's name, or its position.
        node: String,
        /// What it has that the recipe does not cover.
        reason: &'static str,
    },
    /// An activation read by a quantized product that was not calibrated.
    #[error("{} has no calibrated threshold", .0.as_str())]
    Uncalibrated(ValueName),
    /// Weights named by a product that the model does not hold.
    #[error("the model has no initializer {}", .0.as_str())]
    MissingInitializer(ValueName),
    /// A name the quantized model would add that the model already uses.
    #[error("the model already has a tensor named {0}")]
    NameTaken(String),
    /// A model without a matrix that a weights-only model would quantize.
    #[error("the model has no weight matrix to quantize")]
    NoMatrices,
    /// A node with graphs of its own, such as an `If`, whose readings of the
    /// weights are not rewired.
    #[error("the weights of a model with a {0} node cannot be quantized")]
    NestedGraph(String),
    /// A model of an opset whose `DequantizeLinear` cannot give its weights'
    /// type.
    #[error("weights of {dtype:?} quantize from opset {needed}, but the model is of opset {opset}")]
    Opset {
        /// The model's opset.
        opset: i64,
        /// The first opset that can.
        needed: i64,
        /// The weights' type.
        dtype: DType,
    },
    /// Weights that are not floats, or a bias that is not f32.
    #[error("weights of {0:?} cannot be quantized")]
    NotFloat(DType),
    /// Weights holding an infinity or NaN.
    #[error("weights holding non-finite values cannot be quantized")]
    NonFiniteWeights,
    /// A per-channel axis past the weights' rank.
    #[error("weights have no axis {}", .0.index())]
    Axis(Axis),
    /// Weights too large to index.
    #[error("weights too large to quantize")]
    TooLarge,
    /// The interpreter returned no quantized tensor.
    #[error("quantizing weights gave no tensor")]
    NoOutput,
    /// Grids ptxc does not accept.
    #[error(transparent)]
    Grid(#[from] QuantError),
    /// A tensor whose data does not fill its shape.
    #[error(transparent)]
    Tensor(#[from] TensorError),
    /// A quantization the type rules reject.
    #[error(transparent)]
    Type(#[from] TypeError),
    /// The interpreter could not quantize weights.
    #[error(transparent)]
    Interp(#[from] InterpError),
    /// An initializer that could not be read.
    #[error(transparent)]
    Import(#[from] ImportError),
    /// A tensor that could not be written.
    #[error(transparent)]
    Export(#[from] ExportError),
}
