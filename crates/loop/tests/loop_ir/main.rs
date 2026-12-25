//! Loop IR through its public API.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod block_reduce;
mod cache;
mod cache_errors;
mod chain;
mod chain_lower;
mod chain_trace_text;
mod chain_validate;
mod compute_at;
mod compute_build;
mod compute_errors;
mod compute_types;
mod destination;
mod expressions;
mod fused;
mod inline;
mod interp;
mod local;
mod local_input;
mod lower;
mod packed;
mod padded_rows;
mod padding;
mod pipeline;
mod reindex;
mod rfactor;
mod scaled_tiles;
mod schedule_properties;
mod schedule_rules;
mod schedule_support;
mod simplify_properties;
mod simplify_rules;
mod softmax_lower;
mod softmax_sum;
mod softmax_tensor;
mod softmax_warps;
mod staged_output;
mod swizzle;
mod tensorize;
mod tensorize_errors;
mod trace_text;
mod transposed;
mod unroll;
mod validate;
mod values;
mod widened;
mod workload_key;

/// Property tests run `default` cases, or `PROPTEST_CASES` when set, so a
/// longer run needs no code change (`ProptestConfig::with_cases` alone
/// ignores the variable).
pub(crate) fn cases(default: u32) -> proptest::prelude::ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|cases| cases.parse().ok())
        .unwrap_or(default);
    proptest::prelude::ProptestConfig::with_cases(cases)
}
