//! `TensorScatter` of updates that fit the cache, in both modes.

use crate::harness::check_against_reference;
use proptest::prelude::*;
use ptxc_testkit::families::cases::single_node;
use ptxc_testkit::families::scatter::tensor_scatter_cases;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(crate::cases(1024)))]

    #[test]
    fn tensor_scatter_agrees_with_the_reference((op, inputs) in tensor_scatter_cases()) {
        let graph = single_node(op, &inputs);
        check_against_reference(graph, &inputs).map_err(TestCaseError::fail)?;
    }
}
