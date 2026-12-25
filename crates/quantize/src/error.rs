//! Why a model cannot be quantized.

use ptxc_core::{Axis, DType, Dim, QuantError, ShapeError, TensorError};
use ptxc_graph::{NodeError, TypeError, ValueName};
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
    /// type from the quantized one.
    #[error(
        "weights of {weights:?} quantize to {grid:?} from opset {needed}, but the model is of \
         opset {opset}"
    )]
    Opset {
        /// The model's opset.
        opset: i64,
        /// The first opset that can.
        needed: i64,
        /// The weights' type.
        weights: DType,
        /// The quantized type.
        grid: DType,
    },
    /// A weight matrix whose inputs calibration did not see.
    #[error("{} was not seen in calibration, which its weights are quantized for", .0.as_str())]
    UnseenInputs(ValueName),
    /// Moments that are not a sum of `xᵀx`, or are of inputs that were all
    /// zero.
    #[error("input moments must be f32 sums of xᵀx, for inputs that were not all zero")]
    Moments,
    /// Peaks that are not a vector of finite f32, none negative, with one for
    /// each input of the weights they are for.
    #[error("input peaks must be a finite magnitude in f32 for each input of the weights")]
    Peaks,
    /// Rounding errors that are not finite f32.
    #[error("rounding errors must be finite f32")]
    RoundingErrors,
    /// A scalar, which has no inputs for a weight matrix.
    #[error("a scalar is multiplied by no weight matrix")]
    NoInputs,
    /// Moments of more or fewer inputs than a weight matrix has.
    #[error("moments of {} inputs are for no weights of {}", .moments.get(), .inputs.get())]
    InputCount {
        /// How many inputs the moments are of.
        moments: Dim,
        /// How many the weights have.
        inputs: Dim,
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
    /// A matrix too large to have a shape.
    #[error(transparent)]
    Shape(#[from] ShapeError),
    /// A value whose moments the graph cannot compute.
    #[error(transparent)]
    Node(#[from] NodeError),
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
