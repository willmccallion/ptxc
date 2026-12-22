//! `Tuner`: tunes a model's tasks in rounds, as Ansor's task scheduler
//! does: each round the scheduler picks a task, a search proposes points of
//! one of its sketches, the measurer times them, and every measurement
//! trains the cost model and becomes a tuning record.

use crate::measure::{Candidate, MeasureError, Measurer};
use crate::scheduler::TaskScheduler;
use crate::search::{Evolution, EvolutionarySearch, Measured, RandomSearch, SearchStrategy};
use crate::task::Task;
use ptxc_core::Microseconds;
use ptxc_cost_model::{CostModel, LearnedModel, MeasuredRecord};
use ptxc_loop::{LoweredKernel, WorkloadKey};
use ptxc_schedule::{Point, RuleError, Sketch, Sketched, StaleRecord, TuningRecord};
use ptxc_target::Target;
use std::collections::HashMap;
use std::fmt;
use thiserror::Error;

/// How a tuning run spends its trials.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tuning {
    /// The points measured in all, the run's budget.
    pub trials: usize,
    /// The points a round measures.
    pub round: usize,
    /// The seed every round's search derives its own from.
    pub seed: u64,
}

/// What one round measured.
#[derive(Debug)]
pub struct RoundReport {
    /// The task tuned.
    pub task: WorkloadKey,
    /// A record for each point measured correct.
    pub records: Vec<TuningRecord>,
    /// Why each other point has no measurement.
    pub failures: Vec<TuneError>,
    /// The task's best latency after the round.
    pub best: Option<Microseconds>,
}

/// Why a proposed point has no measurement.
#[derive(Debug, Error)]
pub enum TuneError {
    /// The point gives no valid schedule.
    #[error(transparent)]
    Schedule(#[from] RuleError),
    /// The kernel did not measure, or computed the wrong result.
    #[error(transparent)]
    Measure(#[from] MeasureError),
}

/// A task, its sketches with the points measured of each, the traces
/// measured, and its best.
struct TaskState {
    task: Task,
    sketches: Vec<(Sketch, Vec<Measured>)>,
    known: HashMap<String, Microseconds>,
    rounds: usize,
    best: Option<Microseconds>,
}

/// A round's results as they are gathered.
struct Outcome {
    measured: Vec<Measured>,
    trained: Vec<MeasuredRecord>,
    report: RoundReport,
}

/// Tunes tasks on one target, measuring with `M`, ranking with a learned
/// model.
pub struct Tuner<M> {
    target: Target,
    measurer: M,
    model: LearnedModel,
    tuning: Tuning,
    tasks: Vec<TaskState>,
    scheduler: TaskScheduler,
    spent: usize,
    rounds: u64,
}

impl<M: Measurer> Tuner<M> {
    /// A tuner of `tasks` for `target`, measuring with `measurer`, ranking
    /// with `model`, spending as `tuning` says.
    pub fn new(
        tasks: Vec<Task>,
        (target, measurer): (Target, M),
        model: LearnedModel,
        tuning: Tuning,
    ) -> Self {
        let scheduler = TaskScheduler::new(tasks.iter().map(|task| task.occurrences));
        let tasks = tasks.into_iter().map(|task| TaskState::new(task, &target)).collect();
        Self { target, measurer, model, tuning, tasks, scheduler, spent: 0, rounds: 0 }
    }

    /// Takes `records` of an earlier run on the tuner's target as measured:
    /// each task's best, the traces not measured again, and the model's
    /// training. Returns the records of its tasks that no longer replay.
    pub fn resume(&mut self, records: &[TuningRecord]) -> Vec<StaleRecord> {
        let mut stale = Vec::new();
        let mut trained = Vec::new();
        for record in records.iter().filter(|record| record.target == self.target.sm()) {
            let Some(state) = self.tasks.iter_mut().find(|state| state.task.key == record.key)
            else {
                continue;
            };
            match record.replay(&state.task.workload, &self.target) {
                Ok(kernel) => {
                    let (workload, latency) = (record.key, record.latency);
                    trained.push(MeasuredRecord { workload, kernel, latency });
                    state.remember(record.trace.clone(), latency);
                }
                Err(error) => stale.push(error),
            }
        }
        self.model.update(&trained);
        stale
    }

    /// Runs rounds until the trials are spent or every task's space is,
    /// passing each round's report to `on_round`, and stops at the first
    /// error it returns.
    pub fn tune<E>(
        &mut self,
        mut on_round: impl FnMut(RoundReport) -> Result<(), E>,
    ) -> Result<(), E> {
        while self.spent < self.tuning.trials {
            let Some(report) = self.round() else { break };
            on_round(report)?;
        }
        Ok(())
    }

    /// One round of the task the scheduler picks, or none once every
    /// task's space is measured out.
    fn round(&mut self) -> Option<RoundReport> {
        loop {
            let at = self.scheduler.next()?;
            let count = self.tuning.round.min(self.tuning.trials - self.spent);
            let points = self.proposed(at, count);
            if points.is_empty() {
                self.scheduler.retire(at);
                continue;
            }
            self.rounds += 1;
            return Some(self.measured(at, points));
        }
    }

    /// Up to `count` points to measure of task `at`'s sketch whose turn it
    /// is: its default point first, at the task's first round; points at
    /// random until the model has trained; then the evolutionary search's.
    fn proposed(&self, at: usize, count: usize) -> Vec<Point> {
        let state = &self.tasks[at];
        let (sketch, history) = state.turn();
        let seed = self.tuning.seed.wrapping_add(self.rounds);
        let space = sketch.space();
        if state.rounds == 0 {
            let default = sketch.default_point(&self.target);
            let random = RandomSearch::new(seed).propose(&space, history, count);
            let others: Vec<Point> = random.into_iter().filter(|point| *point != default).collect();
            return std::iter::once(default).chain(others).take(count).collect();
        }
        if !self.model.is_trained() {
            return RandomSearch::new(seed).propose(&space, history, count);
        }
        let score = |point: &Point| self.predicted(sketch, point);
        EvolutionarySearch::new(seed, Evolution::DEFAULT, score).propose(&space, history, count)
    }

    /// The model's prediction for `point` of `sketch`, or none where it
    /// gives no schedule.
    fn predicted(&self, sketch: &Sketch, point: &Point) -> Option<f64> {
        let kernel = sketch.sketched(point, &self.target).ok()?.kernel;
        self.model.predict(&[kernel]).first().map(|latency| latency.get().get())
    }

    /// Measures `points` of task `at`'s sketch whose turn it is, each
    /// trace once: a point whose trace was measured before, or is measured
    /// in this round for another point, takes that measurement. Trains the
    /// model on the results and reports them.
    fn measured(&mut self, at: usize, points: Vec<Point>) -> RoundReport {
        let state = &self.tasks[at];
        let sketch = state.turn().0.clone();
        let mut outcome = Outcome::new(state.task.key);
        let mut scheduled: Vec<(Point, String, LoweredKernel)> = Vec::new();
        let mut twins: Vec<(Point, usize)> = Vec::new();
        for point in points {
            match sketch.sketched(&point, &self.target) {
                Ok(Sketched { trace, kernel }) => {
                    if let Some(&latency) = state.known.get(&trace) {
                        outcome.recalled(point, latency);
                    } else if let Some(first) = scheduled.iter().position(|(_, t, _)| *t == trace) {
                        twins.push((point, first));
                    } else {
                        scheduled.push((point, trace, kernel));
                    }
                }
                Err(error) => outcome.failed(point, error.into()),
            }
        }
        self.spent += scheduled.len() + outcome.report.failures.len();
        let candidates: Vec<Candidate> = scheduled
            .iter()
            .map(|(_, _, kernel)| Candidate {
                workload: state.task.workload.clone(),
                kernel: kernel.clone(),
            })
            .collect();
        let latencies = self.measurer.measure(&candidates);
        for (point, first) in twins {
            let latency = latencies.get(first).and_then(|measured| measured.as_ref().ok());
            outcome.measured.push(Measured { point, latency: latency.copied() });
        }
        for ((point, trace, kernel), latency) in scheduled.into_iter().zip(latencies) {
            match latency {
                Ok(latency) => outcome.timed(point, (trace, kernel), (latency, self.target)),
                Err(error) => outcome.failed(point, error.into()),
            }
        }
        self.finish(at, outcome)
    }

    /// Trains the model on `outcome`, adds it to task `at`'s history and
    /// best, and reports it.
    fn finish(&mut self, at: usize, outcome: Outcome) -> RoundReport {
        self.model.update(&outcome.trained);
        let state = &mut self.tasks[at];
        for record in &outcome.report.records {
            state.remember(record.trace.clone(), record.latency);
        }
        let turn = state.rounds % state.sketches.len();
        state.sketches[turn].1.extend(outcome.measured);
        state.rounds += 1;
        self.scheduler.record(at, state.best);
        RoundReport { best: state.best, ..outcome.report }
    }
}

impl TaskState {
    /// `task` with its sketches, the default rule's first, none measured.
    fn new(task: Task, target: &Target) -> Self {
        let sketches =
            task.workload.sketches(target).into_iter().map(|sketch| (sketch, Vec::new()));
        Self { sketches: sketches.collect(), task, known: HashMap::new(), rounds: 0, best: None }
    }

    /// Notes `trace` measured at `latency`, the task's best if fastest.
    fn remember(&mut self, trace: String, latency: Microseconds) {
        let _earlier = self.known.insert(trace, latency);
        if self.best.is_none_or(|best| latency < best) {
            self.best = Some(latency);
        }
    }

    /// The sketch whose turn it is, the sketches taking rounds in turn, and
    /// the points measured of it.
    fn turn(&self) -> &(Sketch, Vec<Measured>) {
        &self.sketches[self.rounds % self.sketches.len()]
    }
}

impl Outcome {
    const fn new(task: WorkloadKey) -> Self {
        let report = RoundReport { task, records: Vec::new(), failures: Vec::new(), best: None };
        Self { measured: Vec::new(), trained: Vec::new(), report }
    }

    /// Notes `point` measured at `latency` on `target`, its schedule's
    /// trace and kernel as given.
    fn timed(
        &mut self,
        point: Point,
        (trace, kernel): (String, LoweredKernel),
        (latency, target): (Microseconds, Target),
    ) {
        let task = self.report.task;
        self.report.records.push(TuningRecord { key: task, target: target.sm(), trace, latency });
        self.trained.push(MeasuredRecord { workload: task, kernel, latency });
        self.measured.push(Measured { point, latency: Some(latency) });
    }

    /// Notes `point` as measured before, at `latency`.
    fn recalled(&mut self, point: Point, latency: Microseconds) {
        self.measured.push(Measured { point, latency: Some(latency) });
    }

    /// Notes `point` unmeasured, for `error`.
    fn failed(&mut self, point: Point, error: TuneError) {
        self.report.failures.push(error);
        self.measured.push(Measured { point, latency: None });
    }
}

impl<M> fmt::Debug for Tuner<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (spent, trials) = (self.spent, self.tuning.trials);
        write!(f, "Tuner({} tasks, {spent} of {trials} trials)", self.tasks.len())
    }
}
