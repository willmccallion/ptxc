//! Every rule's default schedule reads back from its trace's text to the
//! same trace and the same kernel, as a tuning record replays one.

use crate::matmul::{Layout, PLAIN, product};
use crate::{argmax, stage, sum};
use ptxc_core::DType;
use ptxc_loop::{ComputeDef, parse_trace, print_kernel, print_trace};
use ptxc_schedule::default_schedule;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::convolution::{Channels, Conv, ConvTypes, conv, typed_conv};
use std::sync::Arc;

const CONV: Conv = Conv {
    batch: 2,
    size: 7,
    channels: 3,
    features: 5,
    kernel: 3,
    stride: 2,
    dilation: 1,
    pad: 1,
    groups: 1,
};

/// Whether `compute`'s default schedule reads back from its trace's text.
fn reads_back(compute: &Arc<ComputeDef>) {
    let target = preset(SmVersion::SM_89).unwrap();
    let schedule = default_schedule(Arc::clone(compute), &target).unwrap();
    let text = print_trace(&schedule);

    let read = parse_trace(Arc::clone(compute), &text).unwrap();

    assert_eq!(read.trace(), schedule.trace(), "{text}");
    let kernel = print_kernel(&read.validate(&target).unwrap().lower());
    assert_eq!(kernel, print_kernel(&schedule.lower()), "{text}");
}

#[test]
fn every_rule_s_default_schedule_reads_back_from_its_trace() {
    let target = preset(SmVersion::SM_89).unwrap();
    let instruction = *target.mma().first().unwrap();
    let computes = [
        stage(&[4, 300], 0, None),
        stage(&[3, 300], 1, Some(sum)),
        stage(&[64, 8], 1, Some(argmax)),
        product(DType::F32, [2, 70, 45, 20], Layout { b_transposed: true, ..PLAIN }),
        product(DType::F32, [1, 3, 300, 64], PLAIN),
        product(DType::F16, [1, 256, 256, 64], PLAIN),
        conv(CONV, Channels::First),
        typed_conv(CONV, Channels::Last, ConvTypes::of(instruction)),
    ];

    for compute in &computes {
        reads_back(compute);
    }
}
