//! `Attention` in both layouts with grouped key and value heads, every mask
//! kind (a short last axis included), causality, a past, non-pad lengths,
//! softcapping and every QK output.

use crate::harness::check_within;
use proptest::prelude::*;
use ptxc_core::ElementCount;
use ptxc_testkit::compare::Tolerance;
use ptxc_testkit::families::attention::attention_cases;
use ptxc_testkit::families::cases::single_node;
use ptxc_testkit::lowered::run_lowered;
use ptxc_testkit::softmax_sum::{HalfLayout, Hiding, half_attention};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(crate::cases(1024)))]

    #[test]
    fn attention_agrees_with_the_reference((op, inputs) in attention_cases()) {
        let length: u64 = inputs.iter().map(|input| input.shape().element_count().get()).sum();
        let graph = single_node(op, &inputs);
        let length = ElementCount::new(length.max(1));
        let tolerance = |dtype| Tolerance::for_dtype(dtype).for_reduction(length);
        check_within(graph, &inputs, tolerance).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn attention_whose_tiles_divide_it_runs_on_tensor_cores_and_agrees_with_the_reference() {
    let cases = [Hiding::Mask, Hiding::Causal].into_iter().flat_map(|hiding| {
        [HalfLayout::Heads, HalfLayout::SequenceMajor].map(|layout| (hiding, layout))
    });
    for (hiding, layout) in cases {
        let ([_, _, sequence, size], (graph, inputs)) = half_attention(hiding, layout);
        let mut tensorized = false;

        let lowered = run_lowered(graph.clone(), &inputs, |kernel, arguments| {
            tensorized |= ptxc_loop::print_kernel(kernel).contains("reduce_rows");
            ptxc_loop::run(kernel, arguments)
        });

        assert!(lowered.is_ok() && tensorized, "{hiding:?} {layout:?}: {lowered:?}");
        let length = ElementCount::new(sequence * size);
        let tolerance = |dtype| Tolerance::for_dtype(dtype).for_reduction(length);
        check_within(graph, &inputs, tolerance).unwrap();
    }
}
