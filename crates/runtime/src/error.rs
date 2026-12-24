//! `RuntimeError`: why a program did not load or run.

use ptxc_core::{BytesError, DType, Dim, LayoutError, Shape, TensorError};
use ptxc_cuda::{ComputeCapability, CudaError};
use ptxc_target::SmVersion;
use thiserror::Error;

/// Why a program did not load or run.
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// A driver call failed.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// The program was compiled for another GPU.
    #[error("the program targets {program}, but the device is {}.{}; recompile for this GPU", .device.major, .device.minor)]
    Target {
        /// The program's target.
        program: SmVersion,
        /// The device's compute capability.
        device: ComputeCapability,
    },
    /// The wrong number of inputs.
    #[error("the program takes {expected} inputs, but {actual} were given")]
    InputCount {
        /// The program's inputs.
        expected: usize,
        /// The inputs given.
        actual: usize,
    },
    /// An input of the wrong type or shape.
    #[error("input `{name}` must be {dtype:?} of shape {shape:?}")]
    Input {
        /// The input's name.
        name: String,
        /// Its element type.
        dtype: DType,
        /// Its shape.
        shape: Shape,
    },
    /// A program loaded beside one that does not keep the tensor it keeps.
    #[error("the program loaded first keeps no `{0}` of this type and shape to share")]
    State(String),
    /// A decoder's program that does not read tokens into a cache.
    #[error(
        "a decoder's program takes [1, chunk] tokens, where they start and, for several, which is \
         the last, and keeps a cache; the one with inputs {0:?} does not"
    )]
    NotReader(Vec<String>),
    /// A decoder without the program that reads one token.
    #[error("a decoder needs a program that reads one token; none of those given does")]
    NoOneToken,
    /// A decoder's program that returns nothing.
    #[error("a decoder's program returns no logits")]
    NoLogits,
    /// No tokens to read.
    #[error("a decoder was given no tokens to read")]
    NoTokens,
    /// More tokens than a decoder's context has room for.
    #[error("{given} tokens do not fit after the {held} a context of {} holds", .context.get())]
    ContextFull {
        /// The tokens read so far.
        held: usize,
        /// The tokens given.
        given: usize,
        /// The positions the cache has.
        context: Dim,
    },
    /// A size beyond 64 bits.
    #[error("a buffer is too large for the device")]
    TooLarge,
    /// An output that does not fit its shape, which is a runtime bug.
    #[error(transparent)]
    Tensor(#[from] TensorError),
    /// Output bytes that do not decode, which is a runtime bug.
    #[error(transparent)]
    Bytes(#[from] BytesError),
    /// A tensor too large to arrange in its binding's layout on the host.
    #[error(transparent)]
    Layout(#[from] LayoutError),
}
