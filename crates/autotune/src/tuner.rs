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
use ptxc_loop::{WorkloadKey, print_trace};
use ptxc_schedule::{Point, RuleError, Sketch, TuningRecord, default_sketch, sketches};
use ptxc_target::Target;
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

/// A task, its sketches with the points measured of each, and its best.
struct TaskState {
    task: Task,
    sketches: Vec<(Sketch, Vec<Measured>)>,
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

    /// Runs rounds until the trials are spent or every task's space is,
    /// passing each round's report to `on_round`.
    pub fn tune(&mut self, mut on_round: impl FnMut(RoundReport)) {
        while self.spent < self.tuning.trials {
            let Some(report) = self.round() else { return };
            on_round(report);
        }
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
            self.spent += points.len();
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
        let kernel = sketch.schedule(point, &self.target).ok()?.lower();
        self.model.predict(&[kernel]).first().map(|latency| latency.get().get())
    }

    /// Measures `points` of task `at`'s sketch whose turn it is, trains the
    /// model on the results and reports them.
    fn measured(&mut self, at: usize, points: Vec<Point>) -> RoundReport {
        let state = &self.tasks[at];
        let sketch = state.turn().0.clone();
        let mut outcome = Outcome::new(state.task.key);
        let mut scheduled = Vec::new();
        for point in points {
            match sketch.schedule(&point, &self.target) {
                Ok(schedule) => scheduled.push((point, print_trace(&schedule), schedule.lower())),
                Err(error) => outcome.failed(point, error.into()),
            }
        }
        let candidates: Vec<Candidate> = scheduled
            .iter()
            .map(|(_, _, kernel)| Candidate {
                workload: state.task.workload.clone(),
                kernel: kernel.clone(),
            })
            .collect();
        let latencies = self.measurer.measure(&candidates);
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
        let fastest = outcome.report.records.iter().map(|record| record.latency);
        state.best =
            state.best.into_iter().chain(fastest).min_by(|a, b| a.get().total_cmp(&b.get()));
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
        let default = default_sketch(&task.workload, target);
        let default_rule = default.rule();
        let others = sketches(&task.workload, target)
            .into_iter()
            .filter(|sketch| sketch.rule() != default_rule);
        let sketches = std::iter::once(default).chain(others).map(|sketch| (sketch, Vec::new()));
        Self { sketches: sketches.collect(), task, rounds: 0, best: None }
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
        (trace, kernel): (String, ptxc_loop::LoweredKernel),
        (latency, target): (Microseconds, Target),
    ) {
        let task = self.report.task;
        self.report.records.push(TuningRecord { key: task, target: target.sm(), trace, latency });
        self.trained.push(MeasuredRecord { workload: task, kernel, latency });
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
