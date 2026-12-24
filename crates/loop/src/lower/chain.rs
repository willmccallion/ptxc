//! Lowers a validated chain to one kernel, as TVM's `ScheduleOps` realizes
//! a stage computed at a consumer's loop: each attached stage's nest,
//! renumbered after the root's, fills its region in shared memory at the
//! start of the root's innermost serial loop at or outside its loop, and a
//! barrier after it makes the region visible to the block.

use super::context::{Lowerer, StageBuffers, after_stages};
use super::parts::KernelParts;
use super::region::Region;
use super::source::{InputSource, Placement};
use super::{assemble, launch_shape};
use crate::compute::{
    ChainInput, ChainParamId, ChainStageId, ComputeDef, TensorName, TensorParamId, VarName,
};
use crate::expr::VarId;
use crate::schedule::{Attached, ChainSchedule, LoopAnnotation, LoopId, LoopTree, Validated};
use crate::stmt::{Access, BufferId, KernelVar, LoweredKernel, MemScope, Stmt};
use ptxc_core::{Idx, IndexVec};
use std::collections::HashMap;
use std::ops::Range;

/// Where an attached stage runs in the root's nest.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Splice {
    /// Before the whole nest: no serial loop is at or outside its loop.
    Top,
    /// At the start of each iteration of this serial loop.
    Inside(LoopId),
}

/// The kernel's buffers: each chain parameter's, each root output's and
/// each attached stage's shared region.
struct ChainBuffers {
    params: IndexVec<ChainParamId, BufferId>,
    outputs: Vec<BufferId>,
    regions: HashMap<ChainStageId, (BufferId, Region)>,
}

impl ChainSchedule<Validated> {
    /// The chain as one kernel: the root's nest with each attached stage's
    /// spliced in where it is computed.
    pub fn lower(&self) -> LoweredKernel {
        let mut ordered: Vec<&Attached<Validated>> = self.attached().iter().collect();
        ordered.sort_by_key(|found| found.stage());
        let root = self.root();
        let trees = renumbered(root.loops(), &ordered, self);
        let mut parts = KernelParts::of(trees.last().unwrap_or_else(|| root.loops()));
        for (found, tree) in ordered.iter().zip(&trees) {
            let output = &self.chain().stages()[found.stage()].compute().outputs()[0].name;
            let first = tree.loops().len() - found.schedule().loops().loops().len();
            name_after(&mut parts, output, first..tree.loops().len());
        }
        let buffers = self.buffers(&mut parts, &ordered);
        let mut placed: HashMap<Splice, Vec<Stmt>> = HashMap::new();
        for (found, tree) in ordered.iter().zip(&trees) {
            let stage = self.lower_attached(&mut parts, (found, tree), &buffers);
            placed.entry(splice(root.loops(), found.at())).or_default().push(stage);
        }
        let root_buffers = StageBuffers {
            inputs: self.sources(self.chain().root(), &buffers),
            outputs: buffers.outputs.clone(),
            placement: Placement::Root,
        };
        let mut lowerer = Lowerer::wired(&mut parts, root.compute(), root.loops(), root_buffers);
        let top = placed.remove(&Splice::Top).unwrap_or_default();
        lowerer.stages_at = placed
            .into_iter()
            .filter_map(|(splice, stages)| match splice {
                Splice::Inside(id) => Some((id, stages)),
                Splice::Top => None,
            })
            .collect();
        let body = after_stages(top, lowerer.schedule_body(root));
        let body = ordered.iter().rev().fold(body, |body, found| Stmt::Alloc {
            buffer: buffers.regions[&found.stage()].0,
            body: Box::new(body),
        });
        assemble(root.compute().name().as_str(), parts, launch_shape(root.loops()), body)
    }

    /// The kernel's global buffers, the chain's parameters then the root's
    /// outputs, and a shared buffer for each attached stage's region.
    fn buffers(&self, parts: &mut KernelParts, ordered: &[&Attached<Validated>]) -> ChainBuffers {
        let params = self
            .chain()
            .params()
            .iter()
            .map(|param| parts.global(param.name.clone(), param.dtype, &param.shape, Access::Read))
            .collect();
        let root = self.root().compute();
        let outputs = root
            .outputs()
            .iter()
            .map(|output| {
                let shape = root.stored_shape(output);
                parts.global(output.name.clone(), output.dtype.get(), shape, Access::Write)
            })
            .collect();
        let regions = ordered
            .iter()
            .map(|found| {
                let output = &self.chain().stages()[found.stage()].compute().outputs()[0];
                let size = found.region().iter().map(|dim| dim.get()).product();
                let name = format!("{}_region", output.name);
                let scope = MemScope::Shared { swizzle: None };
                let buffer = parts.scratch(&name, output.dtype.get(), scope, size);
                (found.stage(), (buffer, found.region_box().clone()))
            })
            .collect();
        ChainBuffers { params, outputs, regions }
    }

    /// The nest of attached stage `found`, over `tree`, storing its region.
    fn lower_attached(
        &self,
        parts: &mut KernelParts,
        (found, tree): (&Attached<Validated>, &LoopTree),
        buffers: &ChainBuffers,
    ) -> Stmt {
        let compute: &ComputeDef = self.chain().stages()[found.stage()].compute();
        let stage_buffers = StageBuffers {
            inputs: self.sources(found.stage(), buffers),
            outputs: vec![buffers.regions[&found.stage()].0],
            placement: Placement::attached(compute, found.region_box().clone()),
        };
        Lowerer::wired(parts, compute, tree, stage_buffers).schedule_body(found.schedule())
    }

    /// Where each of `stage`'s inputs is read from.
    fn sources(
        &self,
        stage: ChainStageId,
        buffers: &ChainBuffers,
    ) -> IndexVec<TensorParamId, InputSource> {
        let inputs = self.chain().stages()[stage].inputs().iter();
        inputs
            .map(|&input| match input {
                ChainInput::Param(param) => InputSource::Global(buffers.params[param]),
                ChainInput::Stage(read) => {
                    let (buffer, region) = buffers.regions[&read].clone();
                    InputSource::Region { buffer, region }
                }
            })
            .collect()
    }
}

/// Each of `ordered`'s trees renumbered after the root's and those before
/// it, their indices in one arena extending the chain's.
fn renumbered(
    root: &LoopTree,
    ordered: &[&Attached<Validated>],
    chain: &ChainSchedule<Validated>,
) -> Vec<LoopTree> {
    let mut exprs = chain.exprs().clone();
    let mut loops = root.loops().clone();
    let mut trees = Vec::new();
    for found in ordered {
        let tree = found.schedule().loops().appended(&loops, &mut exprs);
        loops = tree.loops().clone();
        trees.push(tree);
    }
    trees
}

/// Where a stage computed at the root's loop `at` runs: inside the
/// innermost serial loop at or outside it, which a bound loop is not.
fn splice(root: &LoopTree, at: LoopId) -> Splice {
    let outside = root.nest().iter().position(|&id| id == at).map_or(0, |found| found + 1);
    root.nest()[..outside]
        .iter()
        .rev()
        .find(|&&id| !matches!(root.loops()[id].annotation, LoopAnnotation::Bound(_)))
        .map_or(Splice::Top, |&id| Splice::Inside(id))
}

/// Names variables `vars`, an attached stage's loops, after its output, so
/// they print apart from the root's loops of the same axes.
fn name_after(parts: &mut KernelParts, output: &TensorName, vars: Range<usize>) {
    let named = |name: &VarName| VarName::new(format!("{output}_{name}"));
    for index in vars {
        let var = &mut parts.vars[VarId::new(index)];
        *var = match var {
            KernelVar::Loop(name) => KernelVar::Loop(named(name)),
            KernelVar::Thread { name, axis } => {
                KernelVar::Thread { name: named(name), axis: *axis }
            }
            KernelVar::Loaded(name) => KernelVar::Loaded(name.clone()),
        };
    }
}
