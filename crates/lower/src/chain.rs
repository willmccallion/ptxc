//! The kernels a group's stages can run as: each stage alone, or a run of
//! stages as one chain (D142), every stage but the last writing one
//! intermediate that only later stages of the run read, so the chain's
//! kernel need never store it.

use crate::stage::{Binding, LoweredGroup, Stage};
use ptxc_core::{Idx, IndexVec};
use ptxc_loop::{
    ChainInput, ChainParamId, ChainStageId, ComputeChain, ComputeDef, LoweredKernel, TensorParam,
};
use std::sync::Arc;

/// The tensors a kernel reads and writes, in the order its parameters
/// read and write them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct KernelBindings {
    /// The tensor bound to each parameter the kernel reads.
    pub reads: Vec<Binding>,
    /// The tensor bound to each parameter the kernel writes.
    pub writes: Vec<Binding>,
}

/// A kernel a group may run.
#[derive(Clone, Debug)]
pub enum GroupKernel<'g> {
    /// One stage on its own.
    Stage(&'g Stage),
    /// A run of stages that may run as one kernel.
    Chain(StageChain<'g>),
}

/// A run of a group's stages as one chain, and the tensors its kernel
/// reads and writes.
#[derive(Clone, Debug)]
pub struct StageChain<'g> {
    stages: &'g [Stage],
    chain: Arc<ComputeChain>,
    reads: Vec<Binding>,
}

impl StageChain<'_> {
    /// The stages, in the order they run on their own where the chain
    /// cannot run as one kernel.
    pub const fn stages(&self) -> &[Stage] {
        self.stages
    }

    /// The chain.
    pub const fn chain(&self) -> &Arc<ComputeChain> {
        &self.chain
    }

    /// The tensors the chain's kernel reads, one per parameter, and the
    /// root's outputs it writes.
    pub fn bindings(&self) -> KernelBindings {
        let root = self.stages.last().map_or_else(Vec::new, |root| root.outputs().to_vec());
        KernelBindings { reads: self.reads.clone(), writes: root }
    }
}

impl GroupKernel<'_> {
    /// The kernels this runs as, each with the tensors it reads and writes:
    /// a chain's one kernel where `fused` gives one, and otherwise each
    /// stage's, which `alone` gives.
    pub fn lowered<E>(
        &self,
        fused: impl FnOnce(&Arc<ComputeChain>) -> Option<LoweredKernel>,
        mut alone: impl FnMut(&Stage) -> Result<LoweredKernel, E>,
    ) -> Result<Vec<(LoweredKernel, KernelBindings)>, E> {
        let stages = match self {
            Self::Stage(stage) => std::slice::from_ref(*stage),
            Self::Chain(chain) => {
                if let Some(kernel) = fused(chain.chain()) {
                    return Ok(vec![(kernel, chain.bindings())]);
                }
                chain.stages()
            }
        };
        stages.iter().map(|stage| Ok((alone(stage)?, stage.bindings()))).collect()
    }
}

impl Stage {
    /// The tensors the stage's kernel reads and writes.
    pub fn bindings(&self) -> KernelBindings {
        KernelBindings {
            reads: self.inputs().iter().copied().collect(),
            writes: self.outputs().to_vec(),
        }
    }
}

impl LoweredGroup {
    /// The kernels the stages may run as, in order: each run of stages
    /// that makes a chain, earliest and then shortest first, as one, and
    /// every other stage alone.
    pub fn kernels(&self) -> Vec<GroupKernel<'_>> {
        let stages = self.stages();
        let mut kernels = Vec::new();
        let mut next = 0;
        for (first, stage) in stages.iter().enumerate() {
            if first < next {
                continue;
            }
            let chained = (first + 1..stages.len())
                .find_map(|last| chain_of(stages, first, last).map(|chain| (last, chain)));
            if let Some((last, chain)) = chained {
                kernels.push(GroupKernel::Chain(chain));
                next = last + 1;
            } else {
                kernels.push(GroupKernel::Stage(stage));
            }
        }
        kernels
    }
}

/// `stages[first..=last]` as a chain, if every stage of it but the last
/// writes one intermediate that no stage after it reads. A stage reads only
/// what earlier ones write, and `ComputeChain::new` requires each to be
/// read by a later stage of the chain.
fn chain_of(stages: &[Stage], first: usize, last: usize) -> Option<StageChain<'_>> {
    let run = &stages[first..=last];
    let (_, produced) = run.split_last()?;
    let produced: Option<Vec<Binding>> = produced
        .iter()
        .map(|stage| match stage.outputs() {
            [only @ Binding::Intermediate(_)] => Some(*only),
            _ => None,
        })
        .collect();
    let produced = produced?;
    let after = &stages[last + 1..];
    let read_after = |binding: &Binding| {
        after.iter().any(|stage| stage.inputs().iter().any(|input| input == binding))
    };
    if produced.iter().any(read_after) {
        return None;
    }
    wired(run, &produced)
}

/// `run` as a chain: each input an intermediate an earlier stage of the
/// run writes reads that stage, and every other input one of the chain's
/// parameters, one per tensor bound.
fn wired<'g>(run: &'g [Stage], produced: &[Binding]) -> Option<StageChain<'g>> {
    let mut reads: Vec<Binding> = Vec::new();
    let mut params: IndexVec<ChainParamId, TensorParam> = IndexVec::new();
    let mut chained: Vec<(Arc<ComputeDef>, Vec<ChainInput>)> = Vec::new();
    for stage in run {
        let mut inputs = Vec::new();
        for (&binding, param) in stage.inputs().iter().zip(stage.compute().inputs().iter()) {
            let writer = produced.iter().position(|found| *found == binding);
            let input = writer.map_or_else(
                || ChainInput::Param(param_of(binding, param, (&mut reads, &mut params))),
                |writer| ChainInput::Stage(ChainStageId::new(writer)),
            );
            inputs.push(input);
        }
        chained.push((Arc::clone(stage.compute()), inputs));
    }
    let chain = ComputeChain::new(params, chained).ok()?;
    Some(StageChain { stages: run, chain: Arc::new(chain), reads })
}

/// The chain parameter `binding` is, added with `param`'s type when no
/// earlier input bound it.
fn param_of(
    binding: Binding,
    param: &TensorParam,
    (reads, params): (&mut Vec<Binding>, &mut IndexVec<ChainParamId, TensorParam>),
) -> ChainParamId {
    if let Some(found) = reads.iter().position(|read| *read == binding) {
        return ChainParamId::new(found);
    }
    reads.push(binding);
    params.push(param.clone())
}

#[cfg(test)]
mod tests {
    use super::GroupKernel;
    use crate::stage::{Binding, IntermediateId, LoweredGroup, Stage};
    use ptxc_core::{DType, Dim, Idx, IndexVec, Shape};
    use ptxc_graph::{Layout, TensorType, ValueId};
    use ptxc_loop::{
        BinaryOp, ComputeBuilder, ComputeDef, ComputeName, ReduceOp, TensorExpr, TensorName,
        VarName,
    };
    use std::sync::Arc;

    fn shape(dims: &[u64]) -> Shape {
        Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap()
    }

    /// `mean[r] = sum over c of x[r, c]`.
    fn row_sum() -> Arc<ComputeDef> {
        let mut compute = ComputeBuilder::new(ComputeName::new("sum"));
        let x = compute.input(TensorName::new("x"), DType::F32, shape(&[4, 6]));
        let (_, row) = compute.spatial(VarName::new("r"), Dim::new(4));
        let (axis, column) = compute.reduce_axis(VarName::new("c"), Dim::new(6));
        let body = Box::new(TensorExpr::load(x, vec![row, column]));
        compute.output(
            TensorName::new("sum"),
            TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![axis], body },
        );
        Arc::new(compute.finish().unwrap())
    }

    /// `y[r, c] = x[r, c] - sum[r]`.
    fn centered() -> Arc<ComputeDef> {
        let mut compute = ComputeBuilder::new(ComputeName::new("centered"));
        let x = compute.input(TensorName::new("x"), DType::F32, shape(&[4, 6]));
        let sum = compute.input(TensorName::new("sum"), DType::F32, shape(&[4]));
        let (_, row) = compute.spatial(VarName::new("r"), Dim::new(4));
        let (_, column) = compute.spatial(VarName::new("c"), Dim::new(6));
        let difference = TensorExpr::Binary(
            BinaryOp::Sub,
            Box::new(TensorExpr::load(x, vec![row, column])),
            Box::new(TensorExpr::load(sum, vec![row])),
        );
        compute.output(TensorName::new("y"), difference);
        Arc::new(compute.finish().unwrap())
    }

    /// `w = z`, a stage reading none of the others' tensors.
    fn copied() -> Arc<ComputeDef> {
        let mut compute = ComputeBuilder::new(ComputeName::new("copy"));
        let z = compute.input(TensorName::new("z"), DType::F32, shape(&[4]));
        let (_, row) = compute.spatial(VarName::new("r"), Dim::new(4));
        compute.output(TensorName::new("w"), TensorExpr::load(z, vec![row]));
        Arc::new(compute.finish().unwrap())
    }

    fn value(index: usize) -> Binding {
        Binding::Value(ValueId::new(index))
    }

    /// The kernels of `stages`, joined by one intermediate of four rows.
    fn kinds(stages: Vec<Stage>) -> Vec<String> {
        let rows = TensorType::new(DType::F32, shape(&[4]), Layout::RowMajor);
        let intermediates: IndexVec<IntermediateId, TensorType> = std::iter::once(rows).collect();
        let group = LoweredGroup::new(intermediates, IndexVec::new(), stages);
        group
            .kernels()
            .into_iter()
            .map(|kernel| match kernel {
                GroupKernel::Stage(stage) => stage.compute().name().to_string(),
                GroupKernel::Chain(chain) => format!("chain of {}", chain.stages().len()),
            })
            .collect()
    }

    #[test]
    fn stages_around_a_chain_that_read_none_of_its_intermediates_leave_it_whole() {
        let sum = Binding::Intermediate(IntermediateId::new(0));
        let (x, y, z, w) = (value(0), value(1), value(2), value(3));
        let chain = || {
            vec![
                Stage::new(row_sum(), std::iter::once(x).collect(), vec![sum]),
                Stage::new(centered(), [x, sum].into_iter().collect(), vec![y]),
            ]
        };
        let copy = || Stage::new(copied(), std::iter::once(z).collect(), vec![w]);

        let after = kinds([chain(), vec![copy()]].concat());
        let before = kinds([vec![copy()], chain()].concat());

        assert_eq!(after, ["chain of 2", "copy"]);
        assert_eq!(before, ["copy", "chain of 2"]);
    }
}
