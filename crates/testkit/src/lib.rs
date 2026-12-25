//! Test infrastructure: tolerance comparison, shared-memory bank conflicts, convolutions as compute definitions, golden files, ONNX test-case loading, ptxas checks, op-family case generators, the target models' checks, running lowered graphs, random graph generation and shrinking, a small decoder read whole or in runs, attention as a softmax sum, tensorized products, and products by scaled weights.

pub mod banks;
pub mod chains;
pub mod compare;
pub mod convolution;
pub mod data;
pub mod decoder;
pub mod families;
pub mod generate;
pub mod golden;
pub mod lowered;
pub mod models;
pub mod onnx_tests;
pub mod pipelined;
pub mod ptxas;
pub mod quantized;
pub mod reading;
pub mod reference;
pub mod row_reductions;
pub mod scaled_weights;
pub mod shrink;
pub mod softmax_sum;
pub mod sums;
pub mod tensorized;
