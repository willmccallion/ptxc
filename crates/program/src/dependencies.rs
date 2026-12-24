//! Which steps must wait for which: two steps whose bytes do not conflict
//! may run at the same time, as XLA records its command buffers.

use crate::buffer_plan::{Buffer, BufferId, Location};
use crate::kernel::{KernelId, KernelSpec, ParamAccess};
use crate::program::Program;
use crate::step::Step;
use ptxc_core::{ByteOffset, Idx, IndexVec, SizeError, define_index};
use std::ops::Range;

define_index!(
    /// A step of a program, by position.
    pub StepIndex
);

impl<C> Program<C> {
    /// The earlier steps each step must follow, as [`dependencies`] gives
    /// them for buffers that share memory where their bytes do.
    pub fn dependencies(&self) -> Result<IndexVec<StepIndex, Vec<StepIndex>>, SizeError> {
        let bytes: IndexVec<BufferId, Bytes> =
            self.buffers().iter().map(|&buffer| Bytes::of(buffer)).collect::<Result<_, _>>()?;
        let share = |first: BufferId, second: BufferId| bytes[first].shares(&bytes[second]);
        Ok(dependencies(self.steps(), self.kernels(), share))
    }
}

/// The earlier steps each of `steps` must follow, latest first.
///
/// Those are the ones that write memory it touches or touch memory it
/// writes, where two buffers are the same memory if they `share` it. A step
/// another of them already follows is left out.
pub fn dependencies(
    steps: &[Step],
    kernels: &IndexVec<KernelId, KernelSpec>,
    share: impl Fn(BufferId, BufferId) -> bool,
) -> IndexVec<StepIndex, Vec<StepIndex>> {
    let touched: Vec<Touched> = steps.iter().map(|step| Touched::by(step, kernels)).collect();
    let mut followed: Vec<Vec<bool>> = Vec::with_capacity(touched.len());
    let mut nearest = IndexVec::new();
    for (at, step) in touched.iter().enumerate() {
        let conflicts = |earlier: usize| step.conflicts(&touched[earlier], &share);
        let (follows, direct) = nearest_conflicts(at, conflicts, &followed);
        followed.push(follows);
        let _step: StepIndex = nearest.push(direct);
    }
    nearest
}

/// Of the steps before `at`, those it follows, given the ones each earlier
/// step `followed`: which they are, and the latest of them that no other
/// already follows.
fn nearest_conflicts(
    at: usize,
    conflicts: impl Fn(usize) -> bool,
    followed: &[Vec<bool>],
) -> (Vec<bool>, Vec<StepIndex>) {
    let mut follows = vec![false; at];
    let mut nearest = Vec::new();
    for earlier in (0..at).rev() {
        if !follows[earlier] && conflicts(earlier) {
            nearest.push(StepIndex::new(earlier));
            follows[earlier] = true;
            for (follows, &through) in follows.iter_mut().zip(&followed[earlier]) {
                *follows |= through;
            }
        }
    }
    (follows, nearest)
}

/// The buffers a step reads and those it writes.
#[derive(Default)]
struct Touched {
    reads: Vec<BufferId>,
    writes: Vec<BufferId>,
}

impl Touched {
    fn by(step: &Step, kernels: &IndexVec<KernelId, KernelSpec>) -> Self {
        let mut touched = Self::default();
        match step {
            Step::Launch { kernel, args } => {
                for (&buffer, access) in args.iter().zip(&kernels[*kernel].params) {
                    match access {
                        ParamAccess::Read => touched.reads.push(buffer),
                        ParamAccess::Write => touched.writes.push(buffer),
                    }
                }
            }
            Step::Copy { from, to } => {
                touched.reads.push(*from);
                touched.writes.push(*to);
            }
        }
        touched
    }

    /// Whether one of the two writes memory the other touches.
    fn conflicts(&self, other: &Self, share: impl Fn(BufferId, BufferId) -> bool) -> bool {
        let any_shared = |ours: &[BufferId], theirs: &[BufferId]| {
            ours.iter().any(|&our| theirs.iter().any(|&their| share(our, their)))
        };
        any_shared(&self.writes, &other.writes)
            || any_shared(&self.writes, &other.reads)
            || any_shared(&self.reads, &other.writes)
    }
}

/// A buffer's bytes: its allocation, by the location it starts at, and the
/// range it takes there.
struct Bytes {
    allocation: Location,
    range: Range<u64>,
}

impl Bytes {
    fn of(buffer: Buffer) -> Result<Self, SizeError> {
        let start = ByteOffset::new(0);
        let (allocation, offset) = match buffer.location {
            Location::Arena(offset) => (Location::Arena(start), offset),
            Location::Constant(offset) => (Location::Constant(start), offset),
            whole @ (Location::Input(_) | Location::Output(_) | Location::State(_)) => {
                (whole, start)
            }
        };
        let size = buffer.elements.in_bytes(buffer.dtype)?;
        Ok(Self { allocation, range: offset.get()..offset.get().saturating_add(size.get()) })
    }

    fn shares(&self, other: &Self) -> bool {
        self.allocation == other.allocation
            && self.range.start.max(other.range.start) < self.range.end.min(other.range.end)
    }
}
