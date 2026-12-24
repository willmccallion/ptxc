//! Compute definitions: what a kernel computes, without saying how.

mod builder;
mod chain;
mod check;
mod compute_def;
mod destination;
mod error;
mod inline;
mod iter_var;
mod names;
mod rebuild;
mod rfactor;
mod scalar;
mod scalar_op;
mod tensor_expr;
pub(crate) mod types;
mod widened;
mod workload_key;

pub use builder::ComputeBuilder;
pub use chain::{ChainError, ChainInput, ChainParamId, ChainStage, ChainStageId, ComputeChain};
pub use compute_def::{ComputeDef, IndexVar, OutputDef, TensorParam};
pub use destination::Destination;
pub use error::ComputeError;
pub use inline::{InlineError, Inlined, InlinedInput, inline};
pub use iter_var::{IterKind, IterVar, IterVarId};
pub use names::{ComputeName, TensorName, VarName};
pub use rfactor::{CombineInput, RfactorError, Rfactored, Slices, rfactor};
pub use scalar::{Constant, Scalar};
pub use scalar_op::{ArgKind, BinaryOp, InfSign, ReduceOp, TieBreak, UnaryOp};
pub use tensor_expr::{TensorExpr, TensorParamId};
pub use workload_key::WorkloadKey;
