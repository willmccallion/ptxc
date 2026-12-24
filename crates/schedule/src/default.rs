//! Heuristic choices for workloads that have no tuning record: a matrix
//! product, or a convolution as an implicit GEMM, is tiled on tensor cores
//! where the target has an `mma` for its types and on CUDA cores
//! otherwise, an injective stage spreads over blocks of threads, a softmax
//! sum is tiled on tensor cores as FlashAttention-2 tiles attention where
//! its tiles divide it and gives each row a thread elsewhere, and any other
//! reduction gives each output element a thread if it reduces no
//! more values than a warp has, and each output row a block whose threads
//! combine through shared memory if it reduces more. Each is a rule at
//! its default point; the rules that apply are a workload's sketches.

use crate::rule::{RuleError, ScheduleRule, Sketch, stage_schedule};
use crate::rules::flash::{self, FlashAttention};
use crate::rules::key_warps::{self, KeyWarps};
use crate::rules::products::{CudaCoreProduct, TensorCoreProduct};
use crate::rules::softmax::is_softmax_sum;
use crate::rules::warp_gemv::{self, WarpGemv};
use crate::rules::{BLOCK_PER_ROW, ELEMENTWISE, THREAD_PER_OUTPUT, THREAD_PER_ROW};
use ptxc_loop::{ComputeDef, IterKind, Schedule, Validated};
use ptxc_target::Target;
use std::sync::Arc;

/// Every rule, in the order the defaults prefer them.
const RULES: [&dyn ScheduleRule; 9] = [
    &WarpGemv,
    &TensorCoreProduct,
    &CudaCoreProduct,
    &FlashAttention,
    &KeyWarps,
    &THREAD_PER_ROW,
    &THREAD_PER_OUTPUT,
    &BLOCK_PER_ROW,
    &ELEMENTWISE,
];

/// The schedule `compute` gets with no tuning record, validated for
/// `target`: its default rule at that rule's default point.
pub fn default_schedule(
    compute: Arc<ComputeDef>,
    target: &Target,
) -> Result<Schedule<Validated>, RuleError> {
    let rule = default_rule(&compute, target);
    let point = rule.default_point(&compute, target);
    stage_schedule(rule, compute, &point, target)
}

/// The sketches of `compute` on `target`: each rule that schedules it.
pub fn sketches(compute: &Arc<ComputeDef>, target: &Target) -> Vec<Sketch> {
    RULES
        .into_iter()
        .filter(|rule| rule.applies(compute, target))
        .map(|rule| Sketch::new(rule, Arc::clone(compute)))
        .collect()
}

/// The sketch of `compute` its default schedule is a point of.
pub fn default_sketch(compute: &Arc<ComputeDef>, target: &Target) -> Sketch {
    Sketch::new(default_rule(compute, target), Arc::clone(compute))
}

/// The rule `compute` takes with no tuning record: the first of the tiled
/// rules that applies; for a softmax sum, FlashAttention-2's tiles on
/// tensor cores where they divide it and a thread per row elsewhere; for
/// any other reduction, a thread per output where
/// it reduces no more values than a warp has (D73) and a block per row
/// where it reduces more; and the elementwise rule for the rest.
fn default_rule(compute: &ComputeDef, target: &Target) -> &'static dyn ScheduleRule {
    if warp_gemv::is_default(compute) {
        return &WarpGemv;
    }
    let tiled = [&TensorCoreProduct as &dyn ScheduleRule, &CudaCoreProduct];
    if let Some(rule) = tiled.into_iter().find(|rule| rule.applies(compute, target)) {
        return rule;
    }
    if flash::is_default(compute, target) {
        return &FlashAttention;
    }
    if key_warps::is_default(compute) {
        return &KeyWarps;
    }
    if is_softmax_sum(compute) {
        return &THREAD_PER_ROW;
    }
    let reduced = compute.iter_vars().iter().filter(|axis| axis.kind == IterKind::Reduce);
    let reduced: Option<u64> = reduced.map(|axis| axis.extent.get()).reduce(u64::saturating_mul);
    let warp = u64::from(target.limits().warp_size.get());
    match reduced {
        Some(length) if length <= warp => &THREAD_PER_OUTPUT,
        Some(_) => &BLOCK_PER_ROW,
        None => &ELEMENTWISE,
    }
}
