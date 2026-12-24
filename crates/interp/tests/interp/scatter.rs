//! `TensorScatter` in both modes, each sample from its own index.

use crate::builders::{assert_close, f32s, i64s, op, try_run};
use ptxc_core::HostTensor;
use ptxc_interp::InterpError;

/// Two samples of four positions of one element, `update` two positions.
fn operands(starts: [i64; 2]) -> [HostTensor; 3] {
    let cache = f32s(&[2, 4, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    [cache, f32s(&[2, 2, 1], &[10.0, 20.0, 30.0, 40.0]), i64s(&[2], &starts)]
}

#[test]
fn each_sample_is_written_from_its_own_index() {
    let written = op("tensor_scatter<axis=1, mode=linear>", "f32[2, 4, 1]", &operands([0, 2]));

    assert_close(&written, &[2, 4, 1], &[10.0, 20.0, 3.0, 4.0, 5.0, 6.0, 30.0, 40.0]);
}

#[test]
fn a_circular_update_goes_on_from_the_start() {
    let written = op("tensor_scatter<axis=1, mode=circular>", "f32[2, 4, 1]", &operands([3, 6]));

    assert_close(&written, &[2, 4, 1], &[20.0, 2.0, 3.0, 10.0, 5.0, 6.0, 30.0, 40.0]);
}

#[test]
fn a_linear_update_past_either_end_is_an_error() {
    let text = "\
graph(%c: f32[2, 4, 1], %u: f32[2, 2, 1], %s: i64[2]) {
  %0 = tensor_scatter<axis=1, mode=linear> %c, %u, %s : f32[2, 4, 1]
  return %0
}
";
    for starts in [[3, 0], [0, -1]] {
        let error = try_run(text, &operands(starts));

        assert!(matches!(error, Err(InterpError::IndexOutOfRange { extent: 4, .. })), "{error:?}");
    }
}
