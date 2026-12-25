//! Traces as text: every schedule's trace reads back to itself, and a line
//! that does not replay says which and why.

use crate::cache::matmul;
use crate::compute_build::{load, shape};
use crate::local::held;
use crate::schedule_properties::{primitive, step};
use crate::schedule_support::{open, reduction};
use proptest::prelude::*;
use ptxc_core::{DType, Dim};
use ptxc_loop::{
    ComputeBuilder, ComputeName, ScheduleError, TensorName, TraceError, TraceErrorKind, VarName,
    parse_trace, print_kernel, print_trace,
};
use std::sync::Arc;

#[test]
fn a_register_tiled_schedule_reads_back_from_its_trace() {
    let compute = matmul([37, 45, 70]);
    let schedule = held(&compute, 8);
    let text = print_trace(&schedule);

    let read = parse_trace(Arc::clone(&compute), &text).unwrap();

    assert_eq!(read.trace(), schedule.trace(), "{text}");
    let target = crate::interp::target();
    let lowered = |schedule: ptxc_loop::Schedule<ptxc_loop::Open>| {
        print_kernel(&schedule.validate(&target).unwrap().lower())
    };
    assert_eq!(lowered(read), lowered(schedule));
}

/// The error the first line of `text` that does not replay on a tiled
/// matmul gives.
fn error(text: &str) -> TraceError {
    parse_trace(matmul([16, 16, 8]), text).err().unwrap()
}

#[test]
fn a_line_that_does_not_replay_names_itself_and_why() {
    let at = |line, kind| TraceError { line, kind };
    let step = |kind: fn(String) -> TraceErrorKind, text: &str| kind(text.to_owned());

    assert_eq!(error("tile %i [4]"), at(1, step(TraceErrorKind::UnknownStep, "tile")));
    assert_eq!(error("split %x [4]"), at(1, step(TraceErrorKind::UnknownLoop, "x")));
    assert_eq!(error("\nsplit %i 4"), at(2, step(TraceErrorKind::Malformed, "split %i 4")));
    assert_eq!(error("split %i [0]"), at(1, step(TraceErrorKind::BadNumber, "0")));
    assert_eq!(error("split %i [x]"), at(1, step(TraceErrorKind::BadNumber, "x")));
    assert_eq!(error("cache_read c %k"), at(1, step(TraceErrorKind::UnknownTensor, "c")));
    assert_eq!(error("reindex a [i] [z]"), at(1, step(TraceErrorKind::UnknownAxis, "z")));
    let mma = "tensorize %i, %j, %k mma.m16n8.f16.f32";
    assert_eq!(error(mma), at(1, step(TraceErrorKind::BadInstruction, "mma.m16n8.f16.f32")));
    let twice = ScheduleError::AlreadyCachedLocal(TensorName::new("a"));
    let held_twice = "cache_local a %k\ncache_local a %k";
    assert_eq!(error(held_twice), at(2, TraceErrorKind::Rejected(twice)));
}

#[test]
fn a_loop_name_two_loops_share_is_ambiguous() {
    // Fusing `i` and `j` makes a loop `i_j`, as an axis of that name is.
    let mut compute = ComputeBuilder::new(ComputeName::new("copy"));
    let x = compute.input(TensorName::new("x"), DType::F32, shape(&[2, 3, 4]));
    let axes: Vec<_> = ["i", "j", "i_j"]
        .into_iter()
        .zip([2, 3, 4])
        .map(|(name, extent)| compute.spatial(VarName::new(name), Dim::new(extent)).1)
        .collect();
    compute.output(TensorName::new("y"), load(x, &axes));
    let compute = Arc::new(compute.finish().unwrap());

    let read = parse_trace(compute, "fuse %i, %j\nunroll %i_j");

    let kind = TraceErrorKind::AmbiguousLoop("i_j".to_owned());
    assert_eq!(read.err(), Some(TraceError { line: 2, kind }));
}

proptest! {
    #![proptest_config(crate::cases(256))]

    /// Whatever splits, fuses and reorders shape a nest, its trace reads
    /// back to the same trace.
    #[test]
    fn every_schedule_reads_back_from_its_trace(
        extents in [1_u64..=6, 1_u64..=6, 1_u64..=5],
        steps in prop::collection::vec(step(), 0..8),
    ) {
        let compute = reduction(extents);
        let (mut schedule, _) = open(&compute);
        for step in &steps {
            let nest = schedule.loops().nest().to_vec();
            if let Some(primitive) = primitive(step, &nest) {
                let _rejected_or_applied = schedule.apply(primitive);
            }
        }

        let read = parse_trace(compute, &print_trace(&schedule)).unwrap();

        prop_assert_eq!(read.trace(), schedule.trace());
    }
}
