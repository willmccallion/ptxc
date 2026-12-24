//! `CompileError`: why a model did not compile, from whichever stage
//! refused it.

use ptxc_codegen::CodegenError;
use ptxc_core::{DType, SizeError};
use ptxc_graph::{PartitionError, ValueId};
use ptxc_graph_opt::{CacheError, PipelineError};
use ptxc_loop::ScheduleError;
use ptxc_lower::LowerError;
use ptxc_onnx::ImportError;
use ptxc_program::ProgramError;
use ptxc_schedule::RuleError;
use thiserror::Error;

/// Why a model did not compile.
#[derive(Debug, Error)]
pub enum CompileError {
    /// The ONNX model did not import.
    #[error(transparent)]
    Import(#[from] ImportError),
    /// A graph pass failed.
    #[error(transparent)]
    Optimize(#[from] PipelineError),
    /// The graph has no cached form.
    #[error(transparent)]
    Cache(#[from] CacheError),
    /// The graph did not partition into groups.
    #[error(transparent)]
    Partition(#[from] PartitionError),
    /// A group did not lower.
    #[error(transparent)]
    Lower(#[from] LowerError),
    /// A schedule did not apply.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    /// A stage's rule did not schedule it.
    #[error(transparent)]
    Rule(#[from] RuleError),
    /// A kernel did not generate.
    #[error(transparent)]
    Codegen(#[from] CodegenError),
    /// A buffer's size overflows.
    #[error(transparent)]
    Size(#[from] SizeError),
    /// The buffers do not fit 64-bit byte offsets.
    #[error("the model's buffers are too large to place")]
    TooLarge,
    /// A stage's kernel has parameters its stage binds no tensor to, which
    /// is a compiler bug.
    #[error("a kernel's parameters do not match its stage's tensors")]
    StageArity,
    /// A constant could not be laid out for its value.
    #[error(transparent)]
    Layout(#[from] ptxc_core::LayoutError),
    /// A graph input or output has no name to bind it by.
    #[error("graph input or output {0:?} has no name")]
    Unnamed(ValueId),
    /// The memory plan gave fewer offsets than it had buffers to place,
    /// which is a compiler bug.
    #[error("the memory plan left an arena buffer without an offset")]
    Unplaced,
    /// The emitted pieces do not form a program, which is a compiler bug.
    #[error("the compiler emitted an inconsistent program: {0}")]
    Program(#[from] ProgramError),
}

impl CompileError {
    /// The element type whose kernels ptxc does not generate, if that is why
    /// the model did not compile.
    #[must_use]
    pub const fn unsupported_dtype(&self) -> Option<DType> {
        match self {
            Self::Lower(LowerError::UnsupportedDType { dtype, .. }) => Some(*dtype),
            _ => None,
        }
    }
}
