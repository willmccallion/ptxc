//! The task scheduler: which task the next round tunes, by how much
//! end-to-end latency a round of it is expected to save, as Ansor's
//! gradient-based task scheduler chooses.

use ptxc_core::Microseconds;

/// The rounds a task's recent progress is measured over: Ansor's window.
const RECENT_ROUNDS: usize = 3;

/// The weight of a task's recent progress against its optimistic forecast:
/// Ansor's α.
const RECENT_WEIGHT: f64 = 0.2;

/// Each task's weight and the best latency it had after each of its rounds.
#[derive(Clone, Debug)]
pub(crate) struct TaskScheduler {
    tasks: Vec<Progress>,
}

/// A task's weight in the model, the best latency after each round, and
/// whether its spaces are measured out.
#[derive(Clone, Debug)]
struct Progress {
    occurrences: f64,
    best_after: Vec<Option<Microseconds>>,
    is_retired: bool,
}

impl TaskScheduler {
    /// A scheduler of tasks, each run `occurrences` times by the model.
    pub(crate) fn new(occurrences: impl IntoIterator<Item = u32>) -> Self {
        let tasks = occurrences
            .into_iter()
            .map(|occurrences| Progress {
                occurrences: f64::from(occurrences),
                best_after: Vec::new(),
                is_retired: false,
            })
            .collect();
        Self { tasks }
    }

    /// The task to tune next: each once in order first, as Ansor warms up,
    /// then the one whose next round is expected to save the most, the
    /// first of equals; none once every task is retired.
    pub(crate) fn next(&self) -> Option<usize> {
        let active = self.tasks.iter().enumerate().filter(|(_, task)| !task.is_retired);
        let active: Vec<(usize, &Progress)> = active.collect();
        if let Some(&(untried, _)) = active.iter().find(|(_, task)| task.best_after.is_empty()) {
            return Some(untried);
        }
        let mut best: Option<(usize, f64)> = None;
        for (at, task) in active {
            let gain = task.expected_gain();
            if best.is_none_or(|(_, most)| gain > most) {
                best = Some((at, gain));
            }
        }
        best.map(|(at, _)| at)
    }

    /// Takes `task` out of the running: its spaces are measured out.
    pub(crate) fn retire(&mut self, task: usize) {
        self.tasks[task].is_retired = true;
    }

    /// Records a round of `task`, after which its best latency is `best`.
    pub(crate) fn record(&mut self, task: usize, best: Option<Microseconds>) {
        self.tasks[task].best_after.push(best);
    }
}

impl Progress {
    /// The model's latency a round of this task is expected to save: its
    /// occurrences times a blend of how fast its best has fallen over its
    /// recent rounds and how fast it would fall were its best to reach zero
    /// in as many rounds again as it has had.
    // NOTE: Ansor's forecast also bounds a task by similar tasks' best
    // throughput; ptxc's tasks share no such measure yet, so the forecast
    // is the optimistic term alone. Ansor's ε-greedy choice of a random task
    // is left out too, as every task's forecast stays above zero.
    fn expected_gain(&self) -> f64 {
        let Some(Some(best)) = self.best_after.last() else { return 0.0 };
        let rounds = self.best_after.len();
        let start = rounds.saturating_sub(RECENT_ROUNDS + 1);
        let recent = match self.best_after[start] {
            Some(before) if rounds - 1 > start => {
                (before.get() - best.get()) / count(rounds - 1 - start)
            }
            _ => 0.0,
        };
        let forecast = best.get() / count(rounds);
        self.occurrences * RECENT_WEIGHT.mul_add(recent, (1.0 - RECENT_WEIGHT) * forecast)
    }
}

/// `rounds` as a float; a tuning run has far fewer than 2^53.
#[allow(clippy::cast_precision_loss, reason = "counts below 2^53 convert exactly")]
const fn count(rounds: usize) -> f64 {
    rounds as f64
}

#[cfg(test)]
mod tests {
    use super::{Progress, TaskScheduler};
    use ptxc_core::Microseconds;

    /// A task run `occurrences` times whose best after each round was
    /// `bests`, none for a round with no measurement.
    fn progress(occurrences: f64, bests: &[Option<f64>]) -> Progress {
        let best_after = bests.iter().map(|best| best.map(Microseconds::new)).collect();
        Progress { occurrences, best_after, is_retired: false }
    }

    #[test]
    fn a_task_s_gain_blends_its_recent_fall_with_its_best_over_its_rounds() {
        // Recent: (19 - 10) / 3 rounds = 3; forecast: 10 / 4 rounds = 2.5;
        // twice 0.2 * 3 + 0.8 * 2.5.
        let early = progress(2.0, &[Some(19.0), Some(13.0), Some(12.0), Some(10.0)]);
        // The window slides: 20 falls out, so recent is again 3; forecast 10 / 5.
        let later = progress(2.0, &[Some(20.0), Some(19.0), Some(13.0), Some(12.0), Some(10.0)]);

        assert!((early.expected_gain() - 5.2).abs() < 1e-12, "{}", early.expected_gain());
        assert!((later.expected_gain() - 4.4).abs() < 1e-12, "{}", later.expected_gain());
    }

    #[test]
    fn a_task_of_one_round_or_none_before_its_window_forecasts_alone() {
        // One round: no fall yet, 0.8 of 12 / 1. A window starting at a
        // round with no measurement has no fall either: 0.8 of 12 / 2.
        let once = progress(1.0, &[Some(12.0)]);
        let unmeasured_start = progress(1.0, &[None, Some(12.0)]);

        assert!((once.expected_gain() - 9.6).abs() < 1e-12, "{}", once.expected_gain());
        let gain = unmeasured_start.expected_gain();
        assert!((gain - 4.8).abs() < 1e-12, "{gain}");
    }

    #[test]
    fn of_tasks_expected_to_save_alike_the_first_goes_next() {
        let mut scheduler = TaskScheduler::new([1, 1]);
        scheduler.record(0, Some(best(10.0)));
        scheduler.record(1, Some(best(10.0)));

        assert_eq!(scheduler.next(), Some(0));
    }

    fn best(latency: f64) -> Microseconds {
        Microseconds::new(latency)
    }

    #[test]
    fn every_task_is_tried_once_in_order_first() {
        let mut scheduler = TaskScheduler::new([1, 1, 1]);
        let mut tried = Vec::new();

        for _ in 0..3 {
            let task = scheduler.next().unwrap();
            tried.push(task);
            scheduler.record(task, Some(best(if task == 0 { 1000.0 } else { 1.0 })));
        }

        assert_eq!(tried, [0, 1, 2]);
    }

    #[test]
    fn the_task_whose_best_weighs_most_in_the_model_goes_next() {
        // 10 µs run 20 times outweighs 100 µs run once.
        let mut scheduler = TaskScheduler::new([1, 20]);
        scheduler.record(0, Some(best(100.0)));
        scheduler.record(1, Some(best(10.0)));

        assert_eq!(scheduler.next(), Some(1));
    }

    #[test]
    fn a_task_improving_lately_is_favoured_over_one_stalled_at_the_same_best() {
        let mut scheduler = TaskScheduler::new([1, 1]);
        for latency in [10.0, 10.0, 10.0] {
            scheduler.record(0, Some(best(latency)));
        }
        for latency in [16.0, 13.0, 10.0] {
            scheduler.record(1, Some(best(latency)));
        }

        assert_eq!(scheduler.next(), Some(1));
    }

    #[test]
    fn a_task_with_no_measurement_waits_behind_one_with() {
        let mut scheduler = TaskScheduler::new([1, 1]);
        scheduler.record(0, None);
        scheduler.record(1, Some(best(1.0)));

        assert_eq!(scheduler.next(), Some(1));
    }

    #[test]
    fn retired_tasks_are_never_chosen_and_none_is_left_after_all() {
        let mut scheduler = TaskScheduler::new([1, 1]);
        scheduler.retire(0);

        assert_eq!(scheduler.next(), Some(1));
        scheduler.retire(1);
        assert_eq!(scheduler.next(), None);
    }
}
