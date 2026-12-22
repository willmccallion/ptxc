//! The `ScheduleRule` trait: which computations a rule applies to and the
//! sketches it produces, as Ansor's sketch rules do: a rule's schedule with
//! its choices left open as knobs, which the search fills in.

use crate::rules::row_chain::{ChainRuleError, row_chain};
use crate::rules::{BLOCK_THREADS, THREADS};
use crate::space::{Point, SearchSpace};
use ptxc_loop::{
    ComputeChain, ComputeDef, LoweredKernel, Open, Schedule, ScheduleError, Validated,
    print_chain_trace, print_trace,
};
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
    /// A chain's schedule at the point does not apply or does not
    /// validate.
    #[error(transparent)]
    Chain(#[from] ChainRuleError),
}

/// A rule applied to one workload: the schedules its points give.
#[derive(Clone)]
pub struct Sketch {
    kind: SketchKind,
}

/// What a sketch schedules.
#[derive(Clone)]
enum SketchKind {
    /// One stage, by a rule.
    Stage { rule: &'static dyn ScheduleRule, compute: Arc<ComputeDef> },
    /// A chain, a block per row of its root (D142).
    Chain(Arc<ComputeChain>),
}

/// The row rule's name, as records and reports show it.
const ROW_CHAIN: &str = "row_chain";

/// A point's schedule as a record holds it, and the kernel it lowers to.
#[derive(Clone, Debug)]
pub struct Sketched {
    /// The schedule's trace, as `print_trace` or `print_chain_trace`
    /// writes it.
    pub trace: String,
    /// The kernel.
    pub kernel: LoweredKernel,
}

impl Sketch {
    pub(crate) const fn new(rule: &'static dyn ScheduleRule, compute: Arc<ComputeDef>) -> Self {
        Self { kind: SketchKind::Stage { rule, compute } }
    }

    /// The sketch of `chain`: its threads per block the one knob.
    pub(crate) const fn chain(chain: Arc<ComputeChain>) -> Self {
        Self { kind: SketchKind::Chain(chain) }
    }

    /// The rule's name.
    pub fn rule(&self) -> &'static str {
        match &self.kind {
            SketchKind::Stage { rule, .. } => rule.name(),
            SketchKind::Chain(_) => ROW_CHAIN,
        }
    }

    /// The rule's knobs.
    pub fn space(&self) -> SearchSpace {
        match &self.kind {
            SketchKind::Stage { rule, .. } => rule.space(),
            SketchKind::Chain(_) => SearchSpace::new(vec![THREADS]),
        }
    }

    /// The point the rule's heuristics choose.
    pub fn default_point(&self, target: &Target) -> Point {
        match &self.kind {
            SketchKind::Stage { rule, compute } => rule.default_point(compute, target),
            SketchKind::Chain(_) => Point::new(vec![BLOCK_THREADS]),
        }
    }

    /// The schedule `point` gives, validated for `target`: its trace and
    /// its kernel.
    pub fn sketched(&self, point: &Point, target: &Target) -> Result<Sketched, RuleError> {
        match &self.kind {
            SketchKind::Stage { rule, compute } => {
                let schedule = stage_schedule(*rule, Arc::clone(compute), point, target)?;
                Ok(Sketched { trace: print_trace(&schedule), kernel: schedule.lower() })
            }
            SketchKind::Chain(chain) => {
                let [threads] = values(ROW_CHAIN, &self.space(), point)?;
                let schedule = row_chain(chain, threads, target)?;
                Ok(Sketched { trace: print_chain_trace(&schedule), kernel: schedule.lower() })
            }
        }
    }
}

/// `compute`'s schedule under `rule` at `point`, validated for `target`.
pub(crate) fn stage_schedule(
    rule: &'static dyn ScheduleRule,
    compute: Arc<ComputeDef>,
    point: &Point,
    target: &Target,
) -> Result<Schedule<Validated>, RuleError> {
    let mut schedule = Schedule::new(compute);
    rule.apply(&mut schedule, point, target)?;
    Ok(schedule.validate(target)?)
}

impl fmt::Debug for Sketch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            SketchKind::Stage { rule, compute } => {
                write!(f, "Sketch({} of {})", rule.name(), compute.name())
            }
            SketchKind::Chain(chain) => {
                let root = chain.stages()[chain.root()].compute().name();
                write!(f, "Sketch({ROW_CHAIN} of a chain into {root})")
            }
        }
    }
}
