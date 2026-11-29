//! Comparing a program's outputs with their references, output by output.

use ptxc_core::{HostTensor, Idx, TensorData};
use ptxc_graph::GraphOutputIndex;
use ptxc_testkit::compare::{Mismatch, OutputsMismatch, Tolerance, compare_outputs};

fn vector(data: impl Into<TensorData>) -> HostTensor {
    HostTensor::vector(data.into())
}

fn references() -> [HostTensor; 2] {
    [vector(vec![1.0_f32]), vector(vec![3_i64])]
}

#[test]
fn each_output_is_held_to_its_own_type_s_tolerance() {
    let close = [vector(vec![1.000_01_f32]), vector(vec![3_i64])];
    let off_by_one = [vector(vec![1.000_01_f32]), vector(vec![4_i64])];

    let accepted = compare_outputs(&close, &references(), Tolerance::for_dtype);
    let refused = compare_outputs(&off_by_one, &references(), Tolerance::for_dtype);

    assert_eq!(accepted, Ok(()));
    let Err(OutputsMismatch::Output { index, mismatch: Mismatch::Values(_) }) = refused else {
        panic!("{refused:?}")
    };
    assert_eq!(index, GraphOutputIndex::new(1));
}

#[test]
fn the_first_output_that_differs_is_reported() {
    let both_off = [vector(vec![2.0_f32]), vector(vec![4_i64])];

    let refused = compare_outputs(&both_off, &references(), Tolerance::for_dtype);

    let Err(mismatch @ OutputsMismatch::Output { index, .. }) = refused else {
        panic!("{refused:?}")
    };
    assert_eq!(index, GraphOutputIndex::new(0));
    assert!(mismatch.to_string().starts_with("output 0: 1 of 1 elements differ"), "{mismatch}");
}

#[test]
fn a_missing_output_is_a_count_mismatch() {
    let one = [vector(vec![1.0_f32])];

    let refused = compare_outputs(&one, &references(), Tolerance::for_dtype);

    assert_eq!(refused, Err(OutputsMismatch::Count { actual: 1, expected: 2 }));
    assert_eq!(refused.unwrap_err().to_string(), "1 outputs, expected 2");
}
