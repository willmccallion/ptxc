//! Lowered graphs, run stage by stage in the loop interpreter, against the
//! reference interpreter.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod activation;
mod attention;
mod elementwise;
mod emitted;
mod fused;
mod gather;
mod harness;
mod int4_weights;
mod int8_weights;
mod layout;
mod matmul;
mod norm;
mod quant;
mod reduce;
mod resize;
mod scatter;
mod shape;
mod split_k;
mod staged_output;
mod window;

/// Property-test cases: `PROPTEST_CASES` if set, else `default`.
pub(crate) fn cases(default: u32) -> u32 {
    std::env::var("PROPTEST_CASES").ok().and_then(|text| text.parse().ok()).unwrap_or(default)
}
