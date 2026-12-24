//! `Compilation<S>`: the pipeline as a typestate, so a stage cannot run
//! out of order: `Imported`, `Optimized`, `Partitioned`, `Lowered`,
//! `Scheduled`, then a `Program`.

use crate::emit::emit;
use crate::error::CompileError;
use crate::tuning_db::recorded_kernel;
use ptxc_core::IndexVec;
use ptxc_graph::{Graph, GroupId, Partitioned as PartitionedGraph};
use ptxc_graph_opt::{GreedyPartitioner, Partitioner, PassManager};
use ptxc_loop::{ComputeChain, ComputeDef, LoweredKernel};
use ptxc_lower::{GroupKernel, KernelBindings, LoweredGroup, Stage};
use ptxc_onnx::{ImportOptions, import_model};
use ptxc_program::Program;
use ptxc_schedule::{StaleRecord, TuningRecords, Workload, default_chain_schedule};
use ptxc_target::Target;
use std::sync::Arc;

/// The pipeline in state `S`, for `target`.
#[derive(Debug)]
pub struct Compilation<S> {
    state: S,
    target: Target,
}

impl<S> Compilation<S> {
    /// The target the compilation is for.
    pub const fn target(&self) -> &Target {
        &self.target
    }
}

/// A graph as imported.
#[derive(Debug)]
pub struct Imported {
    graph: Graph,
}

/// A graph after the graph passes.
#[derive(Debug)]
pub struct Optimized {
    graph: Graph,
}

/// A graph split into fused groups.
#[derive(Debug)]
pub struct Partitioned {
    partitioned: PartitionedGraph,
}

/// Each group lowered to stages.
#[derive(Debug)]
pub struct Lowered {
    partitioned: PartitionedGraph,
    groups: IndexVec<GroupId, LoweredGroup>,
}

/// Each group's kernels, a chain of its stages as one where it schedules
/// (D142) and each other stage alone, with the tensors each reads and
/// writes, in the order they run.
#[derive(Debug)]
pub struct Scheduled {
    pub(crate) partitioned: PartitionedGraph,
    pub(crate) groups: IndexVec<GroupId, LoweredGroup>,
    pub(crate) kernels: IndexVec<GroupId, Vec<(LoweredKernel, KernelBindings)>>,
    /// The records that did not apply, whose stages took their defaults.
    stale: Vec<StaleRecord>,
}

impl Compilation<Imported> {
    /// An ONNX model's graph, imported with `options`.
    pub fn import(
        onnx: &[u8],
        options: &ImportOptions,
        target: Target,
    ) -> Result<Self, CompileError> {
        Ok(Self::from_graph(import_model(onnx, options)?, target))
    }

    /// `graph`, as though imported.
    pub const fn from_graph(graph: Graph, target: Target) -> Self {
        Self { state: Imported { graph }, target }
    }

    /// The graph after the graph passes.
    pub fn optimize(self) -> Result<Compilation<Optimized>, CompileError> {
        let Imported { mut graph } = self.state;
        let _reports = PassManager::standard().run(&mut graph)?;
        Ok(Compilation { state: Optimized { graph }, target: self.target })
    }
}

impl Compilation<Optimized> {
    /// The optimised graph.
    pub(crate) const fn graph(&self) -> &Graph {
        &self.state.graph
    }

    /// The graph split into fused groups by the greedy partitioner (D82).
    pub fn partition(self) -> Result<Compilation<Partitioned>, CompileError> {
        self.partition_with(&GreedyPartitioner)
    }

    /// The graph split into groups by `partitioner`.
    pub fn partition_with(
        self,
        partitioner: &dyn Partitioner,
    ) -> Result<Compilation<Partitioned>, CompileError> {
        let partitioned = partitioner.partition(self.state.graph)?;
        Ok(Compilation { state: Partitioned { partitioned }, target: self.target })
    }
}

impl Compilation<Partitioned> {
    /// Each group lowered to stages, each product that leaves the GPU idle
    /// split along its sum (D75).
    pub fn lower(self) -> Result<Compilation<Lowered>, CompileError> {
        let Partitioned { partitioned } = self.state;
        let target = self.target;
        let split = |compute: &Arc<ComputeDef>| ptxc_schedule::split_k(compute, &target);
        let groups = ptxc_lower::lower(&partitioned)?
            .into_iter()
            .map(|group| group.with_split_reductions(split))
            .collect::<Result<IndexVec<_, _>, _>>()?;
        Ok(Compilation { state: Lowered { partitioned, groups }, target })
    }
}

impl Compilation<Lowered> {
    /// What each kernel the program would run computes, in group then
    /// kernel order: each chain its default schedule takes (D142), and each
    /// other stage; the workloads a schedule is chosen for, and a tuner
    /// tunes.
    pub fn workloads(&self) -> Vec<Workload> {
        let mut workloads = Vec::new();
        for group in &self.state.groups {
            for group_kernel in group.kernels() {
                let stages = match &group_kernel {
                    GroupKernel::Stage(stage) => std::slice::from_ref(*stage),
                    GroupKernel::Chain(chain) => {
                        if default_chain_schedule(chain.chain(), &self.target).is_ok() {
                            workloads.push(Workload::Chain(Arc::clone(chain.chain())));
                            continue;
                        }
                        chain.stages()
                    }
                };
                let alone = stages.iter().map(|stage| Workload::Stage(Arc::clone(stage.compute())));
                workloads.extend(alone);
            }
        }
        workloads
    }

    /// Each stage under its default schedule, lowered to a kernel.
    pub fn schedule(self) -> Result<Compilation<Scheduled>, CompileError> {
        self.schedule_with(&TuningRecords::new())
    }

    /// As `schedule`, but each stage whose workload has a record for the
    /// target takes the record's schedule; a record that no longer applies
    /// is kept, in `stale_records`, and its stage takes its default.
    pub fn schedule_with(
        self,
        records: &TuningRecords,
    ) -> Result<Compilation<Scheduled>, CompileError> {
        let Lowered { partitioned, groups } = self.state;
        let target = self.target;
        let mut stale = Vec::new();
        let mut kernels = IndexVec::new();
        for group in &groups {
            let mut group_kernels = Vec::new();
            for group_kernel in group.kernels() {
                let (mut chain_stale, mut stage_stale) = (Vec::new(), Vec::new());
                let fused = |chain: &Arc<ComputeChain>| {
                    let workload = Workload::Chain(Arc::clone(chain));
                    recorded_kernel(&workload, (records, &target), &mut chain_stale).or_else(|| {
                        default_chain_schedule(chain, &target).ok().map(|schedule| schedule.lower())
                    })
                };
                let alone = |stage: &Stage| {
                    let workload = Workload::Stage(Arc::clone(stage.compute()));
                    match recorded_kernel(&workload, (records, &target), &mut stage_stale) {
                        Some(kernel) => Ok(kernel),
                        None => Ok::<_, CompileError>(workload.default_kernel(&target)?),
                    }
                };
                group_kernels.extend(group_kernel.lowered(fused, alone)?);
                stale.extend(chain_stale.into_iter().chain(stage_stale));
            }
            let _group: GroupId = kernels.push(group_kernels);
        }
        Ok(Compilation { state: Scheduled { partitioned, groups, kernels, stale }, target })
    }
}

impl Compilation<Scheduled> {
    /// The tuning records whose traces no longer applied to their stages.
    pub fn stale_records(&self) -> &[StaleRecord] {
        &self.state.stale
    }

    /// The program: every kernel emitted, every buffer placed.
    pub fn emit(self) -> Result<Program, CompileError> {
        emit(&self.state, &self.target)
    }
}
