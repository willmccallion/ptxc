//! `Executor<S>`: `Eager` launches each step in order on one stream;
//! `Graphed` replays every step as one CUDA graph, recorded once.

use crate::arena::Memory;
use crate::error::RuntimeError;
use crate::io::{download, input_buffers, output_buffers, stage, upload};
use crate::load::LoadedProgram;
use ptxc_core::{HostTensor, IndexVec, Microseconds};
use ptxc_cuda::{
    BlockDim, DeviceBuffer, Event, GraphCapture, GraphExec, GridDim, RecordedId, Stream,
};
use ptxc_program::{Step, StepIndex};
use ptxc_target::{BlockCount, ThreadsPerBlock};

/// Launches each step as it comes.
#[derive(Debug)]
pub struct Eager;

/// Replays every step as one CUDA graph, recorded once on fixed buffers for
/// the inputs and outputs, as `TensorRT` and `PyTorch` replay their graphs.
#[derive(Debug)]
pub struct Graphed {
    stream: Stream,
    inputs: Vec<DeviceBuffer>,
    outputs: Vec<DeviceBuffer>,
    graph: GraphExec,
}

/// A program's inputs on the device and its outputs' buffers, ready to run.
#[derive(Debug)]
pub struct Bound<'e> {
    executor: &'e Executor<Eager>,
    inputs: Vec<DeviceBuffer>,
    outputs: Vec<DeviceBuffer>,
}

impl Bound<'_> {
    /// Queues every step on `stream`, a stream of the program's context,
    /// without waiting for them.
    pub fn enqueue(&self, stream: &Stream) -> Result<(), RuntimeError> {
        let loaded = &self.executor.loaded;
        enqueue(loaded, stream, &memory(loaded, &self.inputs, &self.outputs))
    }

    /// The outputs, read back on `stream` after the work queued on it, such
    /// as the steps `enqueue` queued there, in the program's declared order.
    pub fn outputs(&self, stream: &Stream) -> Result<Vec<HostTensor>, RuntimeError> {
        download(stream, &self.executor.loaded.program, &self.outputs)
    }

    /// Each step's time over `runs` runs on `stream`, in the program's step
    /// order, one sample a run: the time between events recorded before
    /// and after it, as Nsight Systems attributes a stream's time to its
    /// kernels. The gaps between launches count toward the step after.
    pub fn profile(
        &self,
        stream: &Stream,
        runs: usize,
    ) -> Result<Vec<Vec<Microseconds>>, RuntimeError> {
        let loaded = &self.executor.loaded;
        let memory = memory(loaded, &self.inputs, &self.outputs);
        let steps = loaded.program.steps();
        let marks: Vec<Event> =
            (0..=steps.len()).map(|_| loaded.context.event()).collect::<Result<_, _>>()?;
        let mut times = vec![Vec::with_capacity(runs); steps.len()];
        for _ in 0..runs {
            marks[0].record(stream)?;
            for (step, mark) in steps.iter().zip(&marks[1..]) {
                queue_step(loaded, stream, &memory, step)?;
                mark.record(stream)?;
            }
            marks[steps.len()].synchronize()?;
            for (samples, pair) in times.iter_mut().zip(marks.windows(2)) {
                samples.push(pair[1].elapsed_since(&pair[0])?);
            }
        }
        Ok(times)
    }
}

/// A loaded program and the way it runs.
#[derive(Debug)]
pub struct Executor<S> {
    loaded: LoadedProgram,
    state: S,
}

impl Executor<Eager> {
    /// An executor running `loaded`'s steps eagerly.
    pub const fn eager(loaded: LoadedProgram) -> Self {
        Self { loaded, state: Eager }
    }

    /// The outputs for `inputs`, in the program's declared orders.
    pub fn run(&self, inputs: &[HostTensor]) -> Result<Vec<HostTensor>, RuntimeError> {
        let stream = self.loaded.context.stream()?;
        let bound = self.bind(inputs, &stream)?;
        bound.enqueue(&stream)?;
        stream.synchronize()?;
        bound.outputs(&stream)
    }

    /// `inputs` copied to the device on `stream`, after checking each
    /// against its binding, and room for the outputs, so the program can
    /// run repeatedly with no host copies, as the benchmarks time it.
    pub fn bind(&self, inputs: &[HostTensor], stream: &Stream) -> Result<Bound<'_>, RuntimeError> {
        let LoadedProgram { program, context, .. } = &self.loaded;
        let inputs = upload(context, stream, program, inputs)?;
        let outputs = output_buffers(context, program)?;
        Ok(Bound { executor: self, inputs, outputs })
    }

    /// The executor with every step recorded once into a CUDA graph, on
    /// buffers of its own for the inputs and outputs, which each run then
    /// replays with one launch.
    pub fn capture(self) -> Result<Executor<Graphed>, RuntimeError> {
        let LoadedProgram { program, context, .. } = &self.loaded;
        let inputs = input_buffers(context, program)?;
        let outputs = output_buffers(context, program)?;
        let stream = context.stream()?;
        let mut capture = stream.begin_capture()?;
        record(&self.loaded, &mut capture, &memory(&self.loaded, &inputs, &outputs))?;
        let graph = capture.end()?.instantiate()?;
        Ok(Executor { loaded: self.loaded, state: Graphed { stream, inputs, outputs, graph } })
    }
}

impl Executor<Graphed> {
    /// The outputs for `inputs`, in the program's declared orders: the
    /// inputs copied into the recorded buffers, the graph replayed, and the
    /// outputs read back.
    pub fn run(&mut self, inputs: &[HostTensor]) -> Result<Vec<HostTensor>, RuntimeError> {
        self.stage(inputs)?;
        self.enqueue()?;
        self.state.stream.synchronize()?;
        self.outputs()
    }

    /// Copies `inputs` into the recorded buffers on the executor's stream,
    /// after checking each against its binding, for the replays queued
    /// after.
    pub fn stage(&mut self, inputs: &[HostTensor]) -> Result<(), RuntimeError> {
        let Graphed { stream, inputs: staged, .. } = &mut self.state;
        stage(stream, &self.loaded.program, staged, inputs)
    }

    /// Queues one replay on the executor's stream without waiting for it,
    /// on the inputs last staged, leaving the outputs on the device: what
    /// the benchmarks time.
    pub fn enqueue(&self) -> Result<(), RuntimeError> {
        Ok(self.state.graph.launch(&self.state.stream)?)
    }

    /// The outputs, read back on the executor's stream after the replays
    /// queued there, in the program's declared order.
    pub fn outputs(&self) -> Result<Vec<HostTensor>, RuntimeError> {
        download(&self.state.stream, &self.loaded.program, &self.state.outputs)
    }

    /// The stream the executor replays on, for timing its replays.
    pub const fn stream(&self) -> &Stream {
        &self.state.stream
    }
}

/// The device memory a run of `loaded` with `inputs` and `outputs` uses.
const fn memory<'m>(
    loaded: &'m LoadedProgram,
    inputs: &'m [DeviceBuffer],
    outputs: &'m [DeviceBuffer],
) -> Memory<'m> {
    Memory {
        arena: &loaded.arena,
        constants: &loaded.constants,
        inputs,
        outputs,
        states: &loaded.states,
    }
}

/// Queues each of `loaded`'s steps on `stream`, in order.
fn enqueue(
    loaded: &LoadedProgram,
    stream: &Stream,
    memory: &Memory<'_>,
) -> Result<(), RuntimeError> {
    for step in loaded.program.steps() {
        queue_step(loaded, stream, memory, step)?;
    }
    Ok(())
}

/// Records `loaded`'s steps in `capture`, each to run once those it depends
/// on are done, so a replay runs independent ones together.
fn record(
    loaded: &LoadedProgram,
    capture: &mut GraphCapture<'_>,
    memory: &Memory<'_>,
) -> Result<(), RuntimeError> {
    let program = &loaded.program;
    let mut recorded: IndexVec<StepIndex, RecordedId> = IndexVec::new();
    let dependencies = program.dependencies().map_err(|_| RuntimeError::TooLarge)?;
    for (step, earlier) in program.steps().iter().zip(dependencies.iter()) {
        let after: Vec<RecordedId> = earlier.iter().map(|&step| recorded[step]).collect();
        let id = capture.record_after(&after, |stream| queue_step(loaded, stream, memory, step))?;
        let _step: StepIndex = recorded.push(id);
    }
    Ok(())
}

fn queue_step(
    loaded: &LoadedProgram,
    stream: &Stream,
    memory: &Memory<'_>,
    step: &Step,
) -> Result<(), RuntimeError> {
    let program = &loaded.program;
    match step {
        Step::Launch { kernel, args } => {
            let launch = program.kernels()[*kernel].launch;
            let [gx, gy, gz] = launch.grid.map(BlockCount::get);
            let [bx, by, bz] = launch.block.map(ThreadsPerBlock::get);
            let mut call = loaded.functions[*kernel]
                .launch()
                .grid(GridDim::new(gx, gy, gz))
                .block(BlockDim::new(bx, by, bz));
            for &arg in args {
                call = call.arg(memory.slice(program, arg)?);
            }
            Ok(call.launch(stream)?)
        }
        Step::Copy { from, to } => {
            Ok(stream.copy(memory.slice(program, *from)?, memory.slice(program, *to)?)?)
        }
    }
}
