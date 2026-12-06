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
    use super::TaskScheduler;
    use ptxc_core::Microseconds;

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
