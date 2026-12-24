//! The order a program's steps run in: by level, so that independent steps
//! come together and may run at once.

use crate::memory_plan::Level;
use ptxc_core::{Idx, IndexVec};
use ptxc_program::{KernelId, KernelSpec, Step, StepIndex, dependencies};

/// Steps in the order they run, and each one's level, which never falls.
#[derive(Debug)]
pub(crate) struct LevelledSteps {
    pub(crate) steps: Vec<Step>,
    pub(crate) levels: Vec<Level>,
}

/// `steps`, which run in order, sorted by level, so that steps of one level
/// never need each other. Within a level they keep their order.
pub(crate) fn by_level(
    steps: Vec<Step>,
    kernels: &IndexVec<KernelId, KernelSpec>,
) -> LevelledSteps {
    let levels = levels(&dependencies(&steps, kernels, |first, second| first == second));
    let mut levelled: Vec<(Level, Step)> = levels.into_iter().zip(steps).collect();
    levelled.sort_by_key(|&(level, _)| level);
    let (levels, steps) = levelled.into_iter().unzip();
    LevelledSteps { steps, levels }
}

/// Each step's level, one past the highest of the steps it depends on.
pub(crate) fn levels(
    dependencies: &IndexVec<StepIndex, Vec<StepIndex>>,
) -> IndexVec<StepIndex, Level> {
    let mut levels: IndexVec<StepIndex, Level> = IndexVec::new();
    for earlier in dependencies {
        let level = earlier.iter().map(|&step| levels[step].index() + 1).max().unwrap_or(0);
        let _step: StepIndex = levels.push(Level::new(level));
    }
    levels
}
