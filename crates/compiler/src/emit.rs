//! Assembles the scheduled kernels, a buffer for every tensor they touch
//! and the steps into a `Program`.
//!
//! Graph inputs, and outputs a node produces, are bound to the caller's
//! memory before any group runs, so stages write outputs in place. A view
//! shares its input's buffer. The input and output a state keeps as one
//! tensor are one buffer, neither given by the caller nor returned.
//! Constants and tables get their own place in the blob. Other values and
//! each group's intermediates go in the arena, placed once every step is
//! emitted, so buffers never live at the same step can share its bytes.

use crate::compilation::Scheduled;
use crate::error::CompileError;
use crate::levels::by_level;
use crate::memory_plan::{Place, Unplaced, place};
use ptxc_codegen::generate;
use ptxc_core::{ByteOffset, DType, HostTensor, Idx, IndexVec, Shape};
use ptxc_graph::{Graph, ValueDef, ValueId, ValueName};
use ptxc_loop::{Access, LoweredKernel};
use ptxc_lower::{Binding, IntermediateId, KernelBindings, LoweredGroup, View};
use ptxc_program::{
    BUFFER_ALIGNMENT, BufferId, InputIndex, IoBinding, KernelId, KernelSpec, LaunchConfig,
    Location, OutputIndex, ParamAccess, Program, ProgramParts, StateIndex, Step,
};
use ptxc_target::Target;
use std::collections::HashMap;

/// The program for `scheduled`'s kernels.
pub(crate) fn emit(scheduled: &Scheduled, target: &Target) -> Result<Program, CompileError> {
    let graph = scheduled.partitioned.graph();
    let mut emitter = Emitter::new(graph);
    emitter.bind_inputs()?;
    emitter.bind_states()?;
    let copies = emitter.bind_outputs()?;
    for (group, kernels) in scheduled.groups.iter().zip(&scheduled.kernels) {
        emitter.group(group, kernels, target)?;
    }
    for (value, output) in copies {
        let from = emitter.value_buffer(value)?;
        emitter.steps.push(Step::Copy { from, to: output });
    }
    Ok(Program::new(emitter.finish(target)?)?)
}

struct Emitter<'g> {
    graph: &'g Graph,
    values: HashMap<ValueId, BufferId>,
    buffers: IndexVec<BufferId, Unplaced>,
    constants: Vec<u8>,
    kernels: IndexVec<KernelId, KernelSpec>,
    steps: Vec<Step>,
    inputs: IndexVec<InputIndex, IoBinding>,
    outputs: IndexVec<OutputIndex, IoBinding>,
    states: IndexVec<StateIndex, IoBinding>,
}

impl<'g> Emitter<'g> {
    fn new(graph: &'g Graph) -> Self {
        Self {
            graph,
            values: HashMap::new(),
            buffers: IndexVec::new(),
            constants: Vec::new(),
            kernels: IndexVec::new(),
            steps: Vec::new(),
            inputs: IndexVec::new(),
            outputs: IndexVec::new(),
            states: IndexVec::new(),
        }
    }

    /// The program's parts, with the arena planned.
    fn finish(self, target: &Target) -> Result<ProgramParts, CompileError> {
        let levelled = by_level(self.steps, &self.kernels);
        let (buffers, arena) = place(self.buffers, &levelled)?;
        Ok(ProgramParts {
            target: target.sm(),
            kernels: self.kernels,
            constants: self.constants,
            arena,
            buffers,
            steps: levelled.steps,
            inputs: self.inputs,
            outputs: self.outputs,
            states: self.states,
        })
    }

    fn bind_inputs(&mut self) -> Result<(), CompileError> {
        for (index, &value) in self.graph.inputs().iter_enumerated() {
            if self.graph.states().iter().any(|state| state.input == index) {
                continue;
            }
            let name = self.graph.value(value).name();
            let binding = self.io_binding(value, name, self.buffers.next_id())?;
            let location = Location::Input(self.inputs.push(binding));
            let buffer = self.buffer_of(value, location);
            let _new = self.values.insert(value, buffer);
        }
        Ok(())
    }

    /// Binds each state's input and output to one buffer, by the input's
    /// name.
    fn bind_states(&mut self) -> Result<(), CompileError> {
        for state in self.graph.states() {
            let (input, output) =
                (self.graph.inputs()[state.input], self.graph.outputs()[state.output]);
            let name = self.graph.value(input).name();
            let binding = self.io_binding(input, name, self.buffers.next_id())?;
            let location = Location::State(self.states.push(binding));
            let buffer = self.buffer_of(input, location);
            self.values.extend([(input, buffer), (output, buffer)]);
        }
        Ok(())
    }

    /// Binds every output no state keeps, in the graph's order, by the output's own name
    /// (D79). An output a node produces, the first time it appears, is
    /// where the node writes; any other output, an input, a constant or a
    /// repeat, is returned with the value to copy into it once the groups
    /// have run.
    fn bind_outputs(&mut self) -> Result<Vec<(ValueId, BufferId)>, CompileError> {
        let mut copies = Vec::new();
        for (index, &value) in self.graph.outputs().iter_enumerated() {
            if self.graph.states().iter().any(|state| state.output == index) {
                continue;
            }
            let produced = matches!(self.graph.value(value).def(), ValueDef::Output { .. });
            let id = self.output(value, self.graph.output_name(index))?;
            if produced && !self.values.contains_key(&value) {
                let _new = self.values.insert(value, id);
            } else {
                copies.push((value, id));
            }
        }
        Ok(copies)
    }

    /// A new output buffer for `value`, bound as the next output, `name`.
    fn output(
        &mut self,
        value: ValueId,
        name: Option<&ValueName>,
    ) -> Result<BufferId, CompileError> {
        let binding = self.io_binding(value, name, self.buffers.next_id())?;
        let location = Location::Output(self.outputs.push(binding));
        Ok(self.buffer_of(value, location))
    }

    /// The binding of `value`, an input, output or state called `name`, to
    /// `buffer`.
    fn io_binding(
        &self,
        value: ValueId,
        name: Option<&ValueName>,
        buffer: BufferId,
    ) -> Result<IoBinding, CompileError> {
        let name = name.ok_or(CompileError::Unnamed(value))?.as_str().to_owned();
        let ty = self.graph.value(value).ty();
        Ok(IoBinding { name, shape: ty.shape().clone(), buffer, layout: ty.layout() })
    }

    /// A buffer of `value`'s type at `location`.
    fn buffer_of(&mut self, value: ValueId, location: Location) -> BufferId {
        let ty = self.graph.value(value).ty();
        self.buffers.push(Unplaced {
            dtype: ty.dtype(),
            elements: ty.shape().element_count(),
            place: Place::Fixed(location),
        })
    }

    /// `value`'s buffer, placing it on first use: a constant in the blob,
    /// anything else in the arena.
    fn value_buffer(&mut self, value: ValueId) -> Result<BufferId, CompileError> {
        if let Some(&id) = self.values.get(&value) {
            return Ok(id);
        }
        let id = match self.graph.value(value).def() {
            ValueDef::Constant(constant) => {
                let layout = self.graph.value(value).ty().layout();
                let arranged = layout.arrange(self.graph.constant(constant))?;
                self.constant(&arranged)?
            }
            ValueDef::Input(_) | ValueDef::Output { .. } => {
                let ty = self.graph.value(value).ty();
                self.arena_buffer(ty.dtype(), ty.shape())
            }
        };
        let _new = self.values.insert(value, id);
        Ok(id)
    }

    /// A buffer for `tensor` at the next aligned offset of the blob.
    fn constant(&mut self, tensor: &HostTensor) -> Result<BufferId, CompileError> {
        let length = u64::try_from(self.constants.len()).map_err(|_| CompileError::TooLarge)?;
        let offset = ByteOffset::new(length).align_up(BUFFER_ALIGNMENT)?;
        let start = usize::try_from(offset.get()).map_err(|_| CompileError::TooLarge)?;
        self.constants.resize(start, 0);
        self.constants.extend(tensor.data().to_le_bytes());
        let elements = tensor.shape().element_count();
        let place = Place::Fixed(Location::Constant(offset));
        Ok(self.buffers.push(Unplaced { dtype: tensor.dtype(), elements, place }))
    }

    /// A buffer of `dtype` and `shape` in the arena, placed by the plan.
    fn arena_buffer(&mut self, dtype: DType, shape: &Shape) -> BufferId {
        let elements = shape.element_count();
        self.buffers.push(Unplaced { dtype, elements, place: Place::Arena })
    }

    /// `view`'s output as its input's buffer, so no step runs; or, where
    /// the output is already bound to a graph output's memory, a copy into
    /// it.
    fn view(&mut self, view: View) -> Result<(), CompileError> {
        let input = self.value_buffer(view.input())?;
        match self.values.get(&view.output()) {
            Some(&output) => self.steps.push(Step::Copy { from: input, to: output }),
            None => {
                let _new = self.values.insert(view.output(), input);
            }
        }
        Ok(())
    }

    /// Each of `group`'s kernels and a launch of it. An intermediate gets
    /// a buffer only where a launch binds it: one a chain keeps in shared
    /// memory has none.
    fn group(
        &mut self,
        group: &LoweredGroup,
        kernels: &[(LoweredKernel, KernelBindings)],
        target: &Target,
    ) -> Result<(), CompileError> {
        if let Some(view) = group.as_view() {
            return self.view(view);
        }
        let tables = group
            .tables()
            .iter()
            .map(|table| self.constant(table))
            .collect::<Result<Vec<_>, _>>()?;
        let mut intermediates: HashMap<IntermediateId, BufferId> = HashMap::new();
        for (kernel, bindings) in kernels {
            let mut reads = bindings.reads.iter();
            let mut writes = bindings.writes.iter();
            let mut args = Vec::new();
            for param in kernel.params() {
                let binding = match param.access {
                    Access::Read => reads.next(),
                    Access::Write => writes.next(),
                };
                let binding = *binding.ok_or(CompileError::StageArity)?;
                let buffer = match binding {
                    Binding::Value(value) => Some(self.value_buffer(value)?),
                    Binding::Intermediate(id) => {
                        let ty = group.intermediates().get(id).ok_or(CompileError::StageArity)?;
                        let buffer = *intermediates
                            .entry(id)
                            .or_insert_with(|| self.arena_buffer(ty.dtype(), ty.shape()));
                        Some(buffer)
                    }
                    Binding::Table(id) => tables.get(id.index()).copied(),
                };
                args.push(buffer.ok_or(CompileError::StageArity)?);
            }
            let launch = LaunchConfig { grid: kernel.launch().grid, block: kernel.launch().block };
            let ptx = generate(kernel, target)?.to_string();
            let params = kernel.params().iter().map(|param| param_access(param.access)).collect();
            let spec = KernelSpec { name: kernel.name().clone(), ptx, params, launch };
            self.steps.push(Step::Launch { kernel: self.kernels.push(spec), args });
        }
        Ok(())
    }
}

const fn param_access(access: Access) -> ParamAccess {
    match access {
        Access::Read => ParamAccess::Read,
        Access::Write => ParamAccess::Write,
    }
}
