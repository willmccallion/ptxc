//! The rule sets.

mod algebraic;
mod attention;
mod canonical;
mod gelu;
mod grouped_heads;
mod qdq;
mod quantize_moves;
mod rms_norm;
mod sequence_major;
mod unflattened_gemm;
mod weight_scales;

pub(crate) use algebraic::algebraic;
pub(crate) use attention::attention;
pub(crate) use canonical::canonical;
pub(crate) use qdq::qdq;
