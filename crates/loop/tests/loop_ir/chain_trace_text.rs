//! A chain's schedule as text: it reads back to itself, and a line that
//! does not replay says which and why.

use crate::chain_validate::{bind, split_lanes, sum_across_lanes};
use crate::compute_at::{centering, normalizing, rooted};
use ptxc_core::Idx;
use ptxc_loop::{
    AttachError, ChainSchedule, ChainStageId, Open, ScheduleError, ThreadAxis, TraceError,
    TraceErrorKind, VarName, parse_chain_trace, print_chain_trace,
};

/// The normalizing chain on one block per row, the variance and then the
/// mean computed at the row and summed across its threads.
fn normalized_per_row() -> ChainSchedule<Open> {
    let (mut chain, row) = rooted(&normalizing(), |root| {
        let row = root.loops().nest()[0];
        bind(root, row, ThreadAxis::BlockX);
        let [_, lanes] = split_lanes(root, 1);
        bind(root, lanes, ThreadAxis::ThreadX);
        row
    });
    for stage in [1, 0] {
        sum_across_lanes(chain.compute_at(ChainStageId::new(stage), row).unwrap());
    }
    chain
}

#[test]
fn a_chain_s_schedule_reads_back_from_its_text() {
    let chain = normalized_per_row();

    let text = print_chain_trace(&chain);
    let read = parse_chain_trace(normalizing(), &text).unwrap();

    let expected = "\
root
  bind %r blockIdx.x
  split %c [3]
  bind %c.1 threadIdx.x
stage 1 at %r
  split %c [3]
  bind %c.1 threadIdx.x
stage 0 at %r
  split %c [3]
  bind %c.1 threadIdx.x
";
    assert_eq!(text, expected);
    assert_eq!(print_chain_trace(&read), text);
    let traces = |chain: &ChainSchedule<Open>| -> Vec<_> {
        chain.attached().iter().map(|found| found.schedule().trace().clone()).collect()
    };
    assert_eq!(traces(&read), traces(&chain));
}

/// The error `text` gives as the centring chain's schedule.
fn error(text: &str) -> TraceError {
    parse_chain_trace(centering(), text).err().unwrap()
}

const fn at(line: usize, kind: TraceErrorKind) -> TraceError {
    TraceError { line, kind }
}

fn malformed(line: &str) -> TraceErrorKind {
    TraceErrorKind::Malformed(line.to_owned())
}

#[test]
fn a_chain_trace_starts_with_the_root_s_section() {
    assert_eq!(error("  split %c [3]"), at(1, malformed("split %c [3]")));
    assert_eq!(error("\nstage 0 at %r"), at(2, malformed("stage 0 at %r")));
    assert_eq!(error(""), at(1, malformed("")));
}

#[test]
fn a_stage_header_names_a_stage_of_the_chain_and_a_loop_of_the_root() {
    let unknown = |stage: &str| TraceErrorKind::UnknownStage(stage.to_owned());

    assert_eq!(error("root\nstage 0 %r"), at(2, malformed("stage 0 %r")));
    assert_eq!(error("root\nlater 0 at %r"), at(2, malformed("later 0 at %r")));
    assert_eq!(error("root\nstage 2 at %r"), at(2, unknown("2")));
    assert_eq!(error("root\nstage x at %r"), at(2, unknown("x")));
    let loop_ = TraceErrorKind::UnknownLoop("z".to_owned());
    assert_eq!(error("root\nstage 0 at %z"), at(2, loop_));
}

#[test]
fn a_stage_that_cannot_be_placed_or_a_step_that_does_not_replay_names_its_line() {
    let root = error("root\nstage 1 at %r");
    let twice = error("root\nstage 0 at %r\nstage 0 at %r");
    let step = error("root\n  split %r [2]\nstage 0 at %r.0\n\n  bind %z threadIdx.x");
    let rejected = error("root\n  unroll %r\n  unroll %r");

    assert_eq!(root, at(2, TraceErrorKind::Attach(AttachError::Root)));
    let placed = AttachError::AttachedTwice(ChainStageId::new(0));
    assert_eq!(twice, at(3, TraceErrorKind::Attach(placed)));
    assert_eq!(step, at(5, TraceErrorKind::UnknownLoop("z".to_owned())));
    let annotated = ScheduleError::Annotated(VarName::new("r"));
    assert_eq!(rejected, at(3, TraceErrorKind::Rejected(annotated)));
}
