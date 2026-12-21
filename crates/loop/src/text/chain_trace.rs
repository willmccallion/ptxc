//! A chain's schedule as text: the root's trace, then each attached stage's
//! loop and trace, in the order the stages were placed.
//!
//! ```text
//! root
//!   split %r [2]
//!   bind %r.0 blockIdx.x
//! stage 0 at %r.0
//!   split %c [32]
//! ```

use super::schedule::print_trace;
use super::trace::{TraceError, TraceErrorKind, read_loop, replay_lines};
use crate::compute::{ChainStageId, ComputeChain};
use crate::schedule::{ChainSchedule, LoopId, Open, Schedule};
use ptxc_core::Idx;
use std::fmt::Write;
use std::sync::Arc;

/// The header of the root's section.
const ROOT: &str = "root";

/// The text of `chain`'s schedule, which `parse_chain_trace` reads back.
pub fn print_chain_trace<S>(chain: &ChainSchedule<S>) -> String {
    let mut out = String::from(ROOT);
    out.push('\n');
    write_steps(&mut out, &print_trace(chain.root()));
    let root = chain.root().loops();
    for attached in chain.attached() {
        let at = &root.loops()[attached.at()].name;
        let _infallible = writeln!(out, "stage {} at %{at}", attached.stage().index());
        write_steps(&mut out, &print_trace(attached.schedule()));
    }
    out
}

fn write_steps(out: &mut String, trace: &str) {
    for line in trace.lines() {
        let _infallible = writeln!(out, "  {line}");
    }
}

/// A section of a chain trace: its header and its numbered step lines.
struct Section<'t> {
    line: usize,
    header: &'t str,
    steps: Vec<(usize, &'t str)>,
}

/// The schedule of `chain` that `text`, as `print_chain_trace` writes it,
/// builds: the root's steps, then each stage computed at its loop and
/// shaped by its own steps.
pub fn parse_chain_trace(
    chain: Arc<ComputeChain>,
    text: &str,
) -> Result<ChainSchedule<Open>, TraceError> {
    let mut sections = sections(text)?.into_iter();
    let root_section = sections.next().filter(|section| section.header == ROOT);
    let root_section = root_section.ok_or_else(|| first_line_malformed(text))?;
    let mut root = Schedule::new(Arc::clone(chain.stages()[chain.root()].compute()));
    replay_lines(&mut root, root_section.steps)?;
    let at_root = |kind| TraceError { line: root_section.line, kind };
    let mut schedule = ChainSchedule::new(chain, root).map_err(|error| at_root(error.into()))?;
    for section in sections {
        let fail = |kind| TraceError { line: section.line, kind };
        let header = read_header(schedule.chain(), schedule.root(), section.header);
        let (stage, at) = header.map_err(fail)?;
        let attached = schedule.compute_at(stage, at).map_err(|error| fail(error.into()))?;
        replay_lines(attached, section.steps)?;
    }
    Ok(schedule)
}

/// `text`'s sections: each unindented line a header, the indented lines
/// after it its steps; blank lines are skipped.
fn sections(text: &str) -> Result<Vec<Section<'_>>, TraceError> {
    let mut sections: Vec<Section<'_>> = Vec::new();
    for (at, line) in text.lines().enumerate() {
        let number = at + 1;
        if line.trim().is_empty() {
            continue;
        }
        if !line.starts_with(char::is_whitespace) {
            sections.push(Section { line: number, header: line.trim(), steps: Vec::new() });
            continue;
        }
        let Some(section) = sections.last_mut() else {
            let kind = TraceErrorKind::Malformed(line.trim().to_owned());
            return Err(TraceError { line: number, kind });
        };
        section.steps.push((number, line));
    }
    Ok(sections)
}

/// The error for a trace whose first line is not the root's header.
fn first_line_malformed(text: &str) -> TraceError {
    let first = text.lines().enumerate().find(|(_, line)| !line.trim().is_empty());
    let (at, line) = first.unwrap_or((0, ""));
    TraceError { line: at + 1, kind: TraceErrorKind::Malformed(line.trim().to_owned()) }
}

/// The stage and loop of `stage <n> at %<loop>`, the loop the root's.
fn read_header(
    chain: &ComputeChain,
    root: &Schedule<Open>,
    header: &str,
) -> Result<(ChainStageId, LoopId), TraceErrorKind> {
    let malformed = || TraceErrorKind::Malformed(header.to_owned());
    let rest = header.strip_prefix("stage ").ok_or_else(malformed)?;
    let (stage, at) = rest.split_once(" at ").ok_or_else(malformed)?;
    let unknown = || TraceErrorKind::UnknownStage(stage.to_owned());
    let index: usize = stage.trim().parse().map_err(|_| unknown())?;
    if index >= chain.stages().len() {
        return Err(unknown());
    }
    Ok((ChainStageId::new(index), read_loop(root, header, at)?))
}
