//! `ptxc profile`: where a model's time goes on the GPU, kernel by kernel.
//! Each step of an eager run is timed between CUDA events over repeated
//! runs, and the kernels ranked by their median, each named for the ops it
//! was fused from.

use crate::args::ProfileArgs;
use crate::commands::compile::describe;
use crate::commands::run::{program, read_tensor};
use crate::ui;
use anyhow::Context;
use ptxc_core::{HostTensor, Microseconds, TensorData};
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_program::{Program, Step};
use ptxc_runtime::{Executor, load};
use ptxc_target::{BlockCount, ThreadsPerBlock};
use std::process::ExitCode;

/// One step's median time, and what it runs.
#[derive(Clone, PartialEq, Debug)]
struct StepTime {
    /// The kernel and its launch shape, or the copy.
    label: String,
    /// The median of its samples.
    median: Microseconds,
}

/// Profiles `args.model` and lists its slowest kernels.
pub(crate) fn run(args: &ProfileArgs) -> anyhow::Result<ExitCode> {
    ui::section("Profile");
    ui::header("Model", &args.model.display().to_string());
    let program = program(&args.model, &args.dims)?;
    describe(&program)?;
    let inputs = if args.inputs.is_empty() {
        zeros(&program)?
    } else {
        args.inputs.iter().map(|path| read_tensor(path)).collect::<anyhow::Result<_>>()?
    };
    let labels = step_labels(&program);
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    let executor = Executor::eager(load(program, &device)?);
    let stream = device.primary_context().stream()?;
    let bound = executor.bind(&inputs, &stream)?;
    bound.enqueue(&stream)?;
    stream.synchronize()?;
    let times = bound.profile(&stream, args.runs)?;
    report(&ranked(labels, &times), args.top);
    Ok(ExitCode::SUCCESS)
}

/// Zeros of each of `program`'s inputs' type and shape.
fn zeros(program: &Program) -> anyhow::Result<Vec<HostTensor>> {
    program
        .inputs()
        .iter()
        .map(|binding| {
            let dtype = program.buffers()[binding.buffer].dtype;
            let count = binding.shape.element_count();
            let size = count.in_bytes(dtype)?;
            let bytes = vec![0; usize::try_from(size.get())?];
            let data = TensorData::from_le_bytes(dtype, count, &bytes)?;
            HostTensor::new(binding.shape.clone(), data)
                .with_context(|| format!("zeros for the input {}", binding.name))
        })
        .collect()
}

/// What each of `program`'s steps runs, in step order: a kernel's name,
/// which names the ops it was fused from, and its launch shape.
fn step_labels(program: &Program) -> Vec<String> {
    program
        .steps()
        .iter()
        .map(|step| match step {
            Step::Launch { kernel, .. } => {
                let spec = &program.kernels()[*kernel];
                let grid = spec.launch.grid.map(BlockCount::get);
                let block = spec.launch.block.map(ThreadsPerBlock::get);
                format!("{}  grid {grid:?} block {block:?}", spec.name.as_str())
            }
            Step::Copy { .. } => "copy".to_owned(),
        })
        .collect()
}

/// Each step labelled and timed by its median, slowest first.
fn ranked(labels: Vec<String>, times: &[Vec<Microseconds>]) -> Vec<StepTime> {
    let mut steps: Vec<StepTime> = labels
        .into_iter()
        .zip(times)
        .map(|(label, samples)| StepTime { label, median: median(samples) })
        .collect();
    steps.sort_by(|a, b| b.median.get().total_cmp(&a.median.get()));
    steps
}

/// The middle sample, or the lower of the two middle ones.
fn median(samples: &[Microseconds]) -> Microseconds {
    let mut sorted: Vec<f64> = samples.iter().map(|time| time.get()).collect();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len().saturating_sub(1) / 2;
    Microseconds::new(sorted.get(middle).copied().unwrap_or(0.0))
}

/// Prints the total and the `top` slowest steps with their share of it.
fn report(steps: &[StepTime], top: usize) {
    let total = total(steps);
    ui::stat("Steps", &steps.len().to_string());
    ui::stat("Total", &format!("{:.1} us, the sum of each step's median", total.get()));
    ui::section("Slowest steps");
    for (step, share) in steps.iter().take(top).map(|step| (step, percent_of(step.median, total))) {
        ui::stat(
            &format!("{share:5.1}%"),
            &format!("{:>10.1} us  {}", step.median.get(), step.label),
        );
    }
}

/// The sum of the steps' medians.
fn total(steps: &[StepTime]) -> Microseconds {
    Microseconds::new(steps.iter().map(|step| step.median.get()).sum())
}

/// `part` as a percentage of `total`; of no time, any part is 0%.
fn percent_of(part: Microseconds, total: Microseconds) -> f64 {
    100.0 * part.get() / total.get().max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{StepTime, median, percent_of, ranked, step_labels, total, zeros};
    use ptxc_compiler::Compilation;
    use ptxc_core::{DType, Microseconds, TensorData};
    use ptxc_program::Program;
    use ptxc_target::{SmVersion, preset};

    /// The program of the graph `text`, compiled for `sm_89`.
    fn program(text: &str) -> Program {
        let graph = ptxc_graph::text::parse(text, &[]).unwrap();
        let target = preset(SmVersion::SM_89).unwrap();
        let compiled = Compilation::from_graph(graph, target).optimize().unwrap();
        compiled.partition().unwrap().lower().unwrap().schedule().unwrap().emit().unwrap()
    }

    const RELU: &str = "\
graph(%x: f32[2, 3]) {
  %0 = relu %x : f32[2, 3]
  return %0 as %y
}
";

    fn times(values: &[f64]) -> Vec<Microseconds> {
        values.iter().copied().map(Microseconds::new).collect()
    }

    #[test]
    fn steps_are_ranked_slowest_first_by_their_median() {
        let labels = vec!["a".to_owned(), "b".to_owned()];
        let samples = [times(&[1.0, 9.0, 2.0]), times(&[5.0, 4.0, 6.0])];

        let steps = ranked(labels, &samples);

        assert_eq!(
            steps,
            [
                StepTime { label: "b".into(), median: Microseconds::new(5.0) },
                StepTime { label: "a".into(), median: Microseconds::new(2.0) },
            ]
        );
    }

    #[test]
    fn the_median_of_an_even_count_is_the_lower_middle_sample() {
        assert_eq!(median(&times(&[4.0, 1.0, 3.0, 2.0])), Microseconds::new(2.0));
    }

    #[test]
    fn the_median_of_no_samples_is_zero() {
        assert_eq!(median(&[]), Microseconds::new(0.0));
    }

    #[test]
    fn a_step_takes_its_share_of_the_total_as_a_percentage() {
        let steps = [
            StepTime { label: "a".into(), median: Microseconds::new(30.0) },
            StepTime { label: "b".into(), median: Microseconds::new(10.0) },
        ];

        let total = total(&steps);

        assert_eq!(total, Microseconds::new(40.0));
        assert_eq!(percent_of(Microseconds::new(30.0), total), 75.0);
        assert_eq!(percent_of(Microseconds::new(0.0), Microseconds::new(0.0)), 0.0);
    }

    #[test]
    fn each_launch_is_labelled_with_its_kernel_and_launch_shape() {
        let labels = step_labels(&program(RELU));

        let [label] = labels.as_slice() else { panic!("{labels:?}") };
        assert!(label.starts_with("relu_0  grid [") && label.contains("] block ["), "{label}");
    }

    #[test]
    fn profiling_without_inputs_runs_on_zeros_of_each_input_s_type_and_shape() {
        let inputs = zeros(&program(RELU)).unwrap();

        let [input] = inputs.as_slice() else { panic!("{inputs:?}") };
        assert_eq!((input.dtype(), input.shape().dims().len()), (DType::F32, 2));
        let TensorData::F32(values) = input.data() else { panic!("{input:?}") };
        assert_eq!(values, &[0.0; 6]);
    }
}
