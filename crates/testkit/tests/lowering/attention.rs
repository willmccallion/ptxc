//! `Attention` in both layouts with grouped key and value heads, every mask
//! kind (a short last axis included), causality, a past, non-pad lengths,
//! softcapping and every QK output.

use crate::harness::check_within;
use proptest::prelude::*;
use ptxc_core::float::F16;
use ptxc_core::{DType, Dim, ElementCount, HostTensor, Shape, TensorData};
use ptxc_graph::{
    AttentionAttrs, AttentionLayout, AttentionMask, Causality, F32Attr, Op, Presence,
};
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

/// `queries` queries of 4 heads over 2 key heads' cache of 64 keys, two
/// samples filled to `filled`, each query the last of the filled keys.
fn cache_read(queries: u64, filled: [i64; 2]) -> (Op, Vec<HostTensor>) {
    let attrs = AttentionAttrs {
        layout: AttentionLayout::Heads,
        mask: AttentionMask::None,
        causality: Causality::Trailing,
        past: Presence::Absent,
        present: Presence::Absent,
        nonpad_lengths: Presence::Present,
        qk_output: None,
        scale: F32Attr::new(0.25),
        softcap: None,
        softmax_precision: DType::F32,
    };
    let tensor = |dims: [u64; 4], step: u16| {
        let count = u16::try_from(dims.iter().product::<u64>()).unwrap();
        let shape = Shape::new(dims.map(Dim::new).to_vec()).unwrap();
        let values = (0..count).map(|at| f32::from(at.wrapping_mul(step) % 61) / 32.0 - 1.0);
        HostTensor::new(shape, TensorData::F16(values.map(F16::from_f32).collect())).unwrap()
    };
    let (q, k, v) =
        (tensor([2, 4, queries, 32], 7), tensor([2, 2, 64, 32], 11), tensor([2, 2, 64, 32], 23));
    (Op::Attention(attrs), vec![q, k, v, HostTensor::vector(filled.to_vec().into())])
}

/// One query and 16, which take the warps-over-keys and tensor-core
/// kernels, read a cache only as far as it is filled.
#[test]
fn queries_over_a_cache_filled_to_any_length_agree_with_the_reference() {
    for (queries, filled) in [(1, [1, 64]), (1, [7, 33]), (16, [16, 64]), (16, [17, 40])] {
        let (op, inputs) = cache_read(queries, filled);
        let graph = single_node(op, &inputs);
        let tolerance =
            |dtype| Tolerance::for_dtype(dtype).for_reduction(ElementCount::new(64 * 32));

        check_within(graph, &inputs, tolerance)
            .unwrap_or_else(|error| panic!("{queries} queries, {filled:?} filled: {error}"));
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
