//! Runs a graph as ptxc compiles it before codegen, stage by stage.
//!
//! The graph goes through the compiler's standard passes and greedy
//! partition, each group is lowered and its products split where the
//! compiler splits them (D75), and each chain of stages under its default
//! schedule as one kernel where it has one (D142) and each other stage
//! under its own, run by an executor the caller gives, such as the loop
//! interpreter or the GPU: the kernels a compiled program launches.

use ptxc_core::{HostTensor, Idx, LayoutError, TensorError};
use ptxc_graph::{Graph, PartitionError, Partitioned, ValueDef, ValueId};
use ptxc_graph_opt::{GreedyPartitioner, Partitioner, PassManager, PipelineError};
use ptxc_loop::{ComputeChain, ComputeDef, LoweredKernel, ScheduleError};
use ptxc_lower::{Binding, IntermediateId, LowerError, LoweredGroup, Stage, View};
use ptxc_schedule::{RuleError, default_chain_schedule, default_schedule};
use ptxc_target::{SmVersion, UnsupportedSm, preset};
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;

/// Why a lowered graph did not run.
#[derive(Debug, Error)]
pub enum LoweredError<E> {
    /// A graph pass failed.
    #[error(transparent)]
    Optimize(#[from] PipelineError),
    /// The graph did not partition into groups.
    #[error(transparent)]
    Partition(#[from] PartitionError),
    /// Lowering refused a group.
    #[error(transparent)]
    Lower(#[from] LowerError),
    /// A schedule did not apply.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    /// The default schedule's rule refused a stage.
    #[error(transparent)]
    Rule(#[from] RuleError),
    /// The target has no preset.
    #[error(transparent)]
    Target(#[from] UnsupportedSm),
    /// A stage read a tensor no earlier stage wrote, or wrote a table.
    #[error("a stage's binding {0:?} is out of order")]
    Binding(Binding),
    /// A stage's output does not fit the tensor it binds.
    #[error(transparent)]
    Shape(#[from] TensorError),
    /// A graph input or constant could not be laid out for its value.
    #[error(transparent)]
    Layout(#[from] LayoutError),
    /// A stage's executor failed.
    #[error("a stage failed: {0}")]
    Stage(E),
}

/// `graph`'s outputs for `inputs`, optimized and partitioned as the
/// compiler does, each stage's kernel run by `run_stage` on its arguments,
/// returning its outputs flat in its output order.
pub fn run_lowered<E>(
    mut graph: Graph,
    inputs: &[HostTensor],
    run_stage: impl FnMut(&LoweredKernel, &[HostTensor]) -> Result<Vec<HostTensor>, E>,
) -> Result<Vec<HostTensor>, LoweredError<E>> {
    let _reports = PassManager::standard().run(&mut graph)?;
    run_partitioned(&GreedyPartitioner.partition(graph)?, inputs, run_stage)
}

/// `partitioned`'s outputs for `inputs`, as `run_lowered` runs a graph's,
/// each group lowered as `partitioned` groups its nodes.
pub fn run_partitioned<E>(
    partitioned: &Partitioned,
    inputs: &[HostTensor],
    mut run_stage: impl FnMut(&LoweredKernel, &[HostTensor]) -> Result<Vec<HostTensor>, E>,
) -> Result<Vec<HostTensor>, LoweredError<E>> {
    run_with_states(partitioned, inputs, |kernel, arguments, _| run_stage(kernel, arguments))
}

/// As `run_partitioned`, for a graph that keeps tensors between runs: a
/// kernel updating one also gets what its output held before, which it
/// writes only part of.
pub fn run_with_states<E>(
    partitioned: &Partitioned,
    inputs: &[HostTensor],
    mut run_stage: impl FnMut(
        &LoweredKernel,
        &[HostTensor],
        Option<HostTensor>,
    ) -> Result<Vec<HostTensor>, E>,
) -> Result<Vec<HostTensor>, LoweredError<E>> {
    let groups = ptxc_lower::lower(partitioned)?;
    let graph = partitioned.graph();
    let target = preset(SmVersion::SM_89)?;
    let mut tensors = Tensors {
        graph,
        values: graph.inputs().iter().copied().zip(inputs.iter().cloned()).collect(),
        intermediates: HashMap::new(),
        tables: Vec::new(),
    };
    for group in groups {
        let split = |compute: &Arc<ComputeDef>| ptxc_schedule::split_k(compute, &target);
        let group = group.with_split_reductions(split)?;
        if let Some(view) = group.as_view() {
            tensors.view(view)?;
            continue;
        }
        tensors.intermediates.clear();
        tensors.tables = group.tables().iter().cloned().collect();
        for group_kernel in group.kernels() {
            let fused = |chain: &Arc<ComputeChain>| {
                default_chain_schedule(chain, &target).ok().map(|schedule| schedule.lower())
            };
            let alone = |stage: &Stage| {
                Ok::<_, RuleError>(default_schedule(Arc::clone(stage.compute()), &target)?.lower())
            };
            for (kernel, bindings) in group_kernel.lowered(fused, alone)? {
                let arguments = bindings
                    .reads
                    .iter()
                    .map(|&binding| tensors.read(binding))
                    .collect::<Result<Vec<_>, _>>()?;
                let held = bindings.writes.first().and_then(|&binding| tensors.held(binding));
                let outputs = run_stage(&kernel, &arguments, held).map_err(LoweredError::Stage)?;
                for (&binding, flat) in bindings.writes.iter().zip(outputs) {
                    tensors.write(&group, binding, flat)?;
                }
            }
        }
    }
    graph.outputs().iter().map(|&value| tensors.read(Binding::Value(value))).collect()
}

/// Every tensor computed so far: graph values, and the current group's
/// intermediates and tables.
struct Tensors<'g> {
    graph: &'g Graph,
    values: HashMap<ValueId, HostTensor>,
    intermediates: HashMap<IntermediateId, HostTensor>,
    tables: Vec<HostTensor>,
}

impl Tensors<'_> {
    /// The tensor bound to `binding`, its elements in the order its layout
    /// stores them: a stage's outputs are already, and a graph input or a
    /// constant, given row-major, is arranged so (D92).
    fn read<E>(&self, binding: Binding) -> Result<HostTensor, LoweredError<E>> {
        let missing = || LoweredError::Binding(binding);
        match binding {
            Binding::Value(value) => {
                let layout = self.graph.value(value).ty().layout();
                match self.graph.value(value).def() {
                    ValueDef::Constant(constant) => {
                        Ok(layout.arrange(self.graph.constant(constant))?.into_owned())
                    }
                    ValueDef::Input(_) => {
                        let input = self.values.get(&value).ok_or_else(missing)?;
                        Ok(layout.arrange(input)?.into_owned())
                    }
                    ValueDef::Output { .. } => self.values.get(&value).cloned().ok_or_else(missing),
                }
            }
            Binding::Intermediate(id) => self.intermediates.get(&id).cloned().ok_or_else(missing),
            Binding::Table(id) => self.tables.get(id.index()).cloned().ok_or_else(missing),
        }
    }

    /// What the state whose output is `binding` held before the run, if
    /// `binding` is one's.
    fn held(&self, binding: Binding) -> Option<HostTensor> {
        let Binding::Value(value) = binding else { return None };
        let mut states = self.graph.states().iter();
        let state = states.find(|state| self.graph.outputs()[state.output] == value)?;
        self.values.get(&self.graph.inputs()[state.input]).cloned()
    }

    /// Stores `view`'s output: its input's elements, in the same order,
    /// with the output's shape.
    fn view<E>(&mut self, view: View) -> Result<(), LoweredError<E>> {
        let (_, data) = self.read(Binding::Value(view.input()))?.into_parts();
        let shape = self.graph.value(view.output()).ty().shape().clone();
        let _new = self.values.insert(view.output(), HostTensor::new(shape, data)?);
        Ok(())
    }

    /// Stores a stage's flat output with the shape of the tensor it binds.
    fn write<E>(
        &mut self,
        group: &LoweredGroup,
        binding: Binding,
        flat: HostTensor,
    ) -> Result<(), LoweredError<E>> {
        let (_, data) = flat.into_parts();
        match binding {
            Binding::Value(value) => {
                let shape = self.graph.value(value).ty().shape().clone();
                let _new = self.values.insert(value, HostTensor::new(shape, data)?);
            }
            Binding::Intermediate(id) => {
                let shape = group.intermediates()[id].shape().clone();
                let _new = self.intermediates.insert(id, HostTensor::new(shape, data)?);
            }
            Binding::Table(_) => return Err(LoweredError::Binding(binding)),
        }
        Ok(())
    }
}
