//! Profiling an eager run: each step timed apart, every run.

use crate::device::device;
use crate::programs::{compiled, mlp};
use ptxc_runtime::{Executor, load};

#[test]
fn a_profile_times_every_step_once_per_run() {
    let (graph, inputs) = mlp();
    let program = compiled(graph);
    let steps = program.steps().len();
    let executor = Executor::eager(load(program, device()).unwrap());
    let stream = device().primary_context().stream().unwrap();
    let bound = executor.bind(&inputs, &stream).unwrap();

    let times = bound.profile(&stream, 3).unwrap();

    assert_eq!(times.len(), steps);
    assert!(times.iter().all(|samples| samples.len() == 3), "{times:?}");
    assert!(times.iter().flatten().all(|time| time.get() > 0.0), "{times:?}");
}
