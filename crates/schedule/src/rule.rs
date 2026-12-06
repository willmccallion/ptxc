//! The `ScheduleRule` trait: which computations a rule applies to and the
//! sketches it produces, as Ansor's sketch rules do: a rule's schedule with
//! its choices left open as knobs, which the search fills in.

use crate::space::{Point, SearchSpace};
use ptxc_loop::{ComputeDef, Open, Schedule, ScheduleError, Validated};
use ptxc_target::Target;
use std::fmt;
use std::sync::Arc;
use thiserror::Error;

/// A kernel family's schedule, its choices left open.
pub(crate) trait ScheduleRule: Sync {
    /// The rule's name, as records and reports show it.
    fn name(&self) -> &'static str;

    /// Whether the rule schedules `compute` on `target`.
    fn applies(&self, compute: &ComputeDef, target: &Target) -> bool;

    /// The rule's knobs.
    fn space(&self) -> SearchSpace;

    /// The point the rule's heuristics choose for `compute` on `target`,
    /// which a stage with no tuning record takes.
    fn default_point(&self, compute: &Arc<ComputeDef>, target: &Target) -> Point;

    /// Applies the rule to `schedule`, a default nest, at `point`; a point
    /// outside its space is an error.
    fn apply(
        &self,
        schedule: &mut Schedule<Open>,
        point: &Point,
        target: &Target,
    ) -> Result<(), RuleError>;
}

/// `point`'s values, if it has one for each of `N` knobs and is in
/// `space`; else the error `rule` gives for it.
pub(crate) fn values<const N: usize>(
    rule: &'static str,
    space: &SearchSpace,
    point: &Point,
) -> Result<[u64; N], RuleError> {
    let outside = || RuleError::OutsideSpace { rule, point: point.clone() };
    if !space.contains(point) {
        return Err(outside());
    }
    <[u64; N]>::try_from(point.values()).map_err(|_| outside())
}

/// A point that gives no schedule.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RuleError {
    /// The point is not one of the sketch's space.
    #[error("{point} is not a point of rule {rule}'s space")]
    OutsideSpace {
        /// The rule.
        rule: &'static str,
        /// The point.
        point: Point,
    },
    /// The rule does not schedule the computation.
    #[error("rule {rule} does not schedule this computation")]
    NotApplicable {
        /// The rule.
        rule: &'static str,
    },
    /// The schedule the point gives does not apply or does not validate.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
}

/// A rule applied to one compute definition: the schedules its points
/// give.
#[derive(Clone)]
pub struct Sketch {
    rule: &'static dyn ScheduleRule,
    compute: Arc<ComputeDef>,
}

impl Sketch {
    pub(crate) fn new(rule: &'static dyn ScheduleRule, compute: Arc<ComputeDef>) -> Self {
        Self { rule, compute }
    }

    /// The rule's name.
    pub fn rule(&self) -> &'static str {
        self.rule.name()
    }

    /// The rule's knobs.
    pub fn space(&self) -> SearchSpace {
        self.rule.space()
    }

    /// The point the rule's heuristics choose.
    pub fn default_point(&self, target: &Target) -> Point {
        self.rule.default_point(&self.compute, target)
    }

    /// The schedule `point` gives, validated for `target`.
    pub fn schedule(
        &self,
        point: &Point,
        target: &Target,
    ) -> Result<Schedule<Validated>, RuleError> {
        let mut schedule = Schedule::new(Arc::clone(&self.compute));
        self.rule.apply(&mut schedule, point, target)?;
        Ok(schedule.validate(target)?)
    }
}

impl fmt::Debug for Sketch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sketch({} of {})", self.rule(), self.compute.name())
    }
}
