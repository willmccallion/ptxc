//! Traces as text: one line per primitive, loops named as the schedule
//! prints them, read back by replaying each line on the nest the lines
//! before it made, as TVM MetaSchedule's traces are read back as code.

use crate::compute::{ComputeDef, IterVarId, TensorParamId};
use crate::schedule::{
    AttachError, LoopId, Open, Primitive, RowPadding, Schedule, ScheduleError, SplitFactor,
    StageCount, ThreadAxis,
};
use crate::stmt::Swizzle;
use ptxc_core::{DType, Dim};
use ptxc_target::{MmaInstruction, MmaShape};
use std::sync::Arc;
use thiserror::Error;

/// Every axis a loop can be bound to, to read one back by its name.
const THREAD_AXES: [ThreadAxis; 6] = [
    ThreadAxis::BlockX,
    ThreadAxis::BlockY,
    ThreadAxis::BlockZ,
    ThreadAxis::ThreadX,
    ThreadAxis::ThreadY,
    ThreadAxis::ThreadZ,
];

/// A line of a trace that does not replay, and why.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("trace line {line}: {kind}")]
pub struct TraceError {
    /// The line, from 1.
    pub line: usize,
    /// What is wrong with it.
    pub kind: TraceErrorKind,
}

/// Why a trace line does not replay.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TraceErrorKind {
    /// The line does not start with a primitive's name.
    #[error("no primitive is named `{0}`")]
    UnknownStep(String),
    /// The line's arguments do not have the primitive's shape.
    #[error("`{0}` is not a step of that primitive")]
    Malformed(String),
    /// A loop name no loop of the nest has at this line.
    #[error("no loop of the nest is named `{0}`")]
    UnknownLoop(String),
    /// A loop name more than one loop of the nest has.
    #[error("more than one loop of the nest is named `{0}`")]
    AmbiguousLoop(String),
    /// A name no input has.
    #[error("no input is named `{0}`")]
    UnknownTensor(String),
    /// A name no axis has.
    #[error("no axis is named `{0}`")]
    UnknownAxis(String),
    /// A count that is not a number the primitive takes.
    #[error("`{0}` is not a count the step takes")]
    BadNumber(String),
    /// An `mma` instruction that does not parse.
    #[error("`{0}` is not an mma instruction")]
    BadInstruction(String),
    /// The primitive, read, was rejected by the schedule.
    #[error(transparent)]
    Rejected(#[from] ScheduleError),
    /// A chain trace's stage that the chain does not have.
    #[error("the chain has no stage `{0}`")]
    UnknownStage(String),
    /// A chain trace's stage that cannot be computed at its loop.
    #[error(transparent)]
    Attach(#[from] AttachError),
}

/// The schedule `text`, a trace's lines, builds on `compute`'s default
/// nest; blank lines are skipped.
pub fn parse_trace(compute: Arc<ComputeDef>, text: &str) -> Result<Schedule<Open>, TraceError> {
    let mut schedule = Schedule::new(compute);
    replay_lines(&mut schedule, text.lines().enumerate().map(|(at, line)| (at + 1, line)))?;
    Ok(schedule)
}

/// Applies each of `lines`, numbered, to `schedule`; blank lines are
/// skipped.
pub(super) fn replay_lines<'t>(
    schedule: &mut Schedule<Open>,
    lines: impl IntoIterator<Item = (usize, &'t str)>,
) -> Result<(), TraceError> {
    for (line_number, line) in lines {
        let fail = |kind| TraceError { line: line_number, kind };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let step = read_step(schedule, line).map_err(fail)?;
        schedule.apply(step).map_err(|error| fail(error.into()))?;
    }
    Ok(())
}

/// The loop of `schedule`'s nest named `%name` in `line`'s `text`.
pub(super) fn read_loop(
    schedule: &Schedule<Open>,
    line: &str,
    text: &str,
) -> Result<LoopId, TraceErrorKind> {
    Names { schedule, line }.loop_(text)
}

/// The primitive `line` names, its loops resolved against `schedule`.
fn read_step(schedule: &Schedule<Open>, line: &str) -> Result<Primitive, TraceErrorKind> {
    let (name, rest) = line.split_once(' ').unwrap_or((line, ""));
    let names = Names { schedule, line };
    let rest = rest.trim();
    match name {
        "split" => names.split(rest),
        "reorder" => Ok(Primitive::Reorder { order: names.loop_list(rest)? }),
        "fuse" => Ok(Primitive::Fuse { loops: names.loop_list(rest)? }),
        "bind" => names.bind(rest),
        "unroll" => Ok(Primitive::Unroll { loop_: names.loop_(rest)? }),
        "vectorize" => Ok(Primitive::Vectorize { loop_: names.loop_(rest)? }),
        "tensorize" => names.tensorize(rest),
        "cache_read" => {
            let (tensor, at) = names.tensor_at(rest)?;
            Ok(Primitive::CacheRead { tensor, at })
        }
        "cache_local" => {
            let (tensor, at) = names.tensor_at(rest)?;
            Ok(Primitive::CacheLocal { tensor, at })
        }
        "reindex" => names.reindex(rest),
        "swizzle" => names.swizzle(rest),
        "pad_rows" => names.pad_rows(rest),
        "widen" => Ok(Primitive::Widen { tensor: names.tensor(rest)? }),
        "pipeline" => names.pipeline(rest),
        "stage_output" if rest.is_empty() => Ok(Primitive::StageOutput),
        "stage_output" => Err(TraceErrorKind::Malformed(rest.to_owned())),
        other => Err(TraceErrorKind::UnknownStep(other.to_owned())),
    }
}

/// Resolves the names on one line against the schedule replayed so far.
struct Names<'s> {
    schedule: &'s Schedule<Open>,
    line: &'s str,
}

impl Names<'_> {
    fn malformed(&self) -> TraceErrorKind {
        TraceErrorKind::Malformed(self.line.to_owned())
    }

    /// The loop of the nest named `%name`.
    fn loop_(&self, text: &str) -> Result<LoopId, TraceErrorKind> {
        let name = text.trim().strip_prefix('%').ok_or_else(|| self.malformed())?;
        let tree = self.schedule.loops();
        let mut named = tree.nest().iter().filter(|&&id| tree.loops()[id].name.as_str() == name);
        match (named.next(), named.next()) {
            (Some(&id), None) => Ok(id),
            (None, _) => Err(TraceErrorKind::UnknownLoop(name.to_owned())),
            (Some(_), Some(_)) => Err(TraceErrorKind::AmbiguousLoop(name.to_owned())),
        }
    }

    /// Loops separated by commas.
    fn loop_list(&self, text: &str) -> Result<Vec<LoopId>, TraceErrorKind> {
        text.split(',').map(|name| self.loop_(name)).collect()
    }

    /// The input named `name`.
    fn tensor(&self, name: &str) -> Result<TensorParamId, TraceErrorKind> {
        let inputs = self.schedule.compute().inputs();
        inputs
            .iter_enumerated()
            .find(|(_, input)| input.name.as_str() == name)
            .map(|(tensor, _)| tensor)
            .ok_or_else(|| TraceErrorKind::UnknownTensor(name.to_owned()))
    }

    /// The axis named `name`.
    fn axis(&self, name: &str) -> Result<IterVarId, TraceErrorKind> {
        let axes = self.schedule.compute().iter_vars();
        axes.iter_enumerated()
            .find(|(_, axis)| axis.name.as_str() == name)
            .map(|(axis, _)| axis)
            .ok_or_else(|| TraceErrorKind::UnknownAxis(name.to_owned()))
    }

    /// `text`'s two words, or none if it has another count.
    fn two<'t>(&self, text: &'t str) -> Result<(&'t str, &'t str), TraceErrorKind> {
        match text.split_whitespace().collect::<Vec<_>>()[..] {
            [first, second] => Ok((first, second)),
            _ => Err(self.malformed()),
        }
    }

    /// `split %loop [f, ...]`.
    fn split(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let (loop_, factors) = text.split_once('[').ok_or_else(|| self.malformed())?;
        let factors = factors.strip_suffix(']').ok_or_else(|| self.malformed())?;
        let factors = factors
            .split(',')
            .map(|factor| number(factor).and_then(|factor| known(SplitFactor::new(factor), factor)))
            .collect::<Result<_, _>>()?;
        Ok(Primitive::Split { loop_: self.loop_(loop_)?, factors })
    }

    /// `bind %loop threadIdx.x`.
    fn bind(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let (loop_, axis) = self.two(text)?;
        let axis = THREAD_AXES
            .into_iter()
            .find(|found| found.name() == axis)
            .ok_or_else(|| self.malformed())?;
        Ok(Primitive::Bind { loop_: self.loop_(loop_)?, axis })
    }

    /// `tensorize %m, %n, %k mma.m16n8k16.f16.f32`.
    fn tensorize(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let (loops, instruction) = text.rsplit_once(' ').ok_or_else(|| self.malformed())?;
        let [m, n, k] =
            <[LoopId; 3]>::try_from(self.loop_list(loops)?).map_err(|_| self.malformed())?;
        Ok(Primitive::Tensorize { m, n, k, instruction: mma_instruction(instruction)? })
    }

    /// `<tensor> %loop`.
    fn tensor_at(&self, text: &str) -> Result<(TensorParamId, LoopId), TraceErrorKind> {
        let (tensor, at) = self.two(text)?;
        Ok((self.tensor(tensor)?, self.loop_(at)?))
    }

    /// `reindex <tensor> [axis, ...] [axis, ...] ...`.
    fn reindex(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let (tensor, groups) = text.split_once(' ').ok_or_else(|| self.malformed())?;
        let groups = groups
            .split(']')
            .map(str::trim)
            .filter(|group| !group.is_empty())
            .map(|group| {
                let axes = group.strip_prefix('[').ok_or_else(|| self.malformed())?;
                axes.split(',').map(|axis| self.axis(axis.trim())).collect()
            })
            .collect::<Result<_, _>>()?;
        Ok(Primitive::Reindex { tensor: self.tensor(tensor)?, groups })
    }

    /// `swizzle <tensor> <bits> <unit> <shift>`.
    fn swizzle(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let [tensor, bits, unit, shift] =
            <[&str; 4]>::try_from(text.split_whitespace().collect::<Vec<_>>())
                .map_err(|_| self.malformed())?;
        let small = |text: &str| {
            number(text).and_then(|value| {
                u32::try_from(value).map_err(|_| TraceErrorKind::BadNumber(text.to_owned()))
            })
        };
        let (bits, unit, shift) = (small(bits)?, small(unit)?, small(shift)?);
        let swizzle = Swizzle::new(bits, unit, shift).ok_or_else(|| self.malformed())?;
        Ok(Primitive::Swizzle { tensor: self.tensor(tensor)?, swizzle })
    }

    /// `pad_rows <tensor> <elements>`.
    fn pad_rows(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let (tensor, elements) = self.two(text)?;
        let padding = number(elements).and_then(|value| known(RowPadding::new(value), value))?;
        Ok(Primitive::PadRows { tensor: self.tensor(tensor)?, padding })
    }

    /// `pipeline %loop <stages>`.
    fn pipeline(&self, text: &str) -> Result<Primitive, TraceErrorKind> {
        let (loop_, stages) = self.two(text)?;
        let count = number(stages)?;
        let stages = u32::try_from(count).ok().and_then(StageCount::new);
        Ok(Primitive::Pipeline { loop_: self.loop_(loop_)?, stages: known(stages, count)? })
    }
}

/// `text` as a count.
fn number(text: &str) -> Result<u64, TraceErrorKind> {
    text.trim().parse().map_err(|_| TraceErrorKind::BadNumber(text.trim().to_owned()))
}

/// `made`, the newtype of `value`, or the reason it is not one.
fn known<T>(made: Option<T>, value: u64) -> Result<T, TraceErrorKind> {
    made.ok_or_else(|| TraceErrorKind::BadNumber(value.to_string()))
}

/// `mma.m<M>n<N>k<K>.<multiplicands>.<accumulator>`.
fn mma_instruction(text: &str) -> Result<MmaInstruction, TraceErrorKind> {
    let bad = || TraceErrorKind::BadInstruction(text.to_owned());
    let mut parts = text.split('.');
    let (Some("mma"), Some(shape), Some(multiplicands), Some(accumulator), None) =
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(bad());
    };
    let shape = shape.strip_prefix('m').ok_or_else(bad)?;
    let (m, rest) = shape.split_once('n').ok_or_else(bad)?;
    let (n, k) = rest.split_once('k').ok_or_else(bad)?;
    let dim = |text: &str| text.parse().map(Dim::new).map_err(|_| bad());
    let shape = MmaShape { m: dim(m)?, n: dim(n)?, k: dim(k)? };
    let dtype = |name| DType::from_name(name).ok_or_else(bad);
    Ok(MmaInstruction {
        shape,
        multiplicands: dtype(multiplicands)?,
        accumulator: dtype(accumulator)?,
    })
}
