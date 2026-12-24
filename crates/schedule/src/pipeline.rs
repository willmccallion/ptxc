//! cp.async software pipelining: how many stages a default schedule fills
//! its staged loop ahead by.

use ptxc_core::ByteSize;
use ptxc_loop::StageCount;
use ptxc_target::Target;

/// `wanted` stages for a loop staging `step` bytes a step, or as many as
/// `target`'s shared memory holds beside the `held` bytes staged outside
/// the loop if fewer, if that is at least two.
pub(crate) fn stages_for(
    (step, held): (ByteSize, ByteSize),
    wanted: StageCount,
    target: &Target,
) -> Option<StageCount> {
    let limit = u64::from(target.limits().block.smem.get());
    let fitting = limit.saturating_sub(held.get()).checked_div(step.get())?;
    let stages = fitting.min(u64::from(wanted.get()));
    StageCount::new(u32::try_from(stages).ok()?)
}

#[cfg(test)]
mod tests {
    use super::stages_for;
    use ptxc_core::ByteSize;
    use ptxc_loop::StageCount;
    use ptxc_target::{SmVersion, preset};

    #[test]
    fn a_loop_takes_the_stages_it_wants_or_as_many_as_fit_if_at_least_two() {
        let target = preset(SmVersion::SM_89).unwrap();
        let four = StageCount::new(4).unwrap();
        let kib = |count: u64| ByteSize::new(count * 1024);

        let stages = [4, 16, 24, 25].map(|step| stages_for((kib(step), kib(0)), four, &target));

        let expected = [StageCount::new(4), StageCount::new(3), StageCount::new(2), None];
        assert_eq!(stages, expected);
    }

    #[test]
    fn tiles_held_outside_the_loop_leave_its_stages_the_rest() {
        let target = preset(SmVersion::SM_89).unwrap();
        let four = StageCount::new(4).unwrap();
        let kib = |count: u64| ByteSize::new(count * 1024);

        let stages = [0, 16, 17, 64].map(|held| stages_for((kib(16), kib(held)), four, &target));

        assert_eq!(stages, [StageCount::new(3), StageCount::new(2), None, None]);
    }
}
