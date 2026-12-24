//! `ComputeChain`: stages that run in one kernel, each reading the kernel's
//! global inputs or an earlier stage's output, as TVM's stages joined by
//! `compute_at` and Halide's funcs computed at a loop of their consumer
//! are.

use super::compute_def::{ComputeDef, TensorParam};
use super::tensor_expr::TensorParamId;
use ptxc_core::{Idx, IndexVec};
use std::sync::Arc;
use thiserror::Error;

ptxc_core::define_index!(
    /// A stage of a chain, in run order: each reads only earlier ones, and
    /// the last, the root, is read by none.
    pub ChainStageId
);

ptxc_core::define_index!(
    /// A global tensor a chain's kernel reads.
    pub ChainParamId
);

/// Where a stage's input comes from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ChainInput {
    /// One of the kernel's global inputs.
    Param(ChainParamId),
    /// An earlier stage's one output.
    Stage(ChainStageId),
}

/// One stage: its definition and where each of its inputs comes from.
#[derive(Clone, Debug)]
pub struct ChainStage {
    compute: Arc<ComputeDef>,
    inputs: IndexVec<TensorParamId, ChainInput>,
}

impl ChainStage {
    /// The stage's definition.
    pub const fn compute(&self) -> &Arc<ComputeDef> {
        &self.compute
    }

    /// Where each input comes from, in the definition's order.
    pub const fn inputs(&self) -> &IndexVec<TensorParamId, ChainInput> {
        &self.inputs
    }
}

/// Why stages do not make a chain.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum ChainError {
    /// The chain has no stages.
    #[error("a chain needs a stage")]
    Empty,
    /// A stage gives an input for each of its definition's inputs.
    #[error("stage {stage} gives {given} inputs for a definition of {expected}")]
    Arity {
        /// The stage.
        stage: usize,
        /// The inputs given.
        given: usize,
        /// The definition's inputs.
        expected: usize,
    },
    /// An input names a parameter the chain does not have.
    #[error("stage {stage} reads parameter {param}, which the chain does not have")]
    UnknownParam {
        /// The stage.
        stage: usize,
        /// The parameter named.
        param: usize,
    },
    /// An input names a stage that does not run before it.
    #[error("stage {stage} reads stage {read}, which does not run before it")]
    NotEarlier {
        /// The stage.
        stage: usize,
        /// The stage read.
        read: usize,
    },
    /// An input's element type, shape or layout differs from what it reads.
    #[error("stage {stage}'s input {input} is not the tensor it reads")]
    Mismatched {
        /// The stage.
        stage: usize,
        /// The input.
        input: usize,
    },
    /// A stage read by a later one gives one output, which the later one
    /// reads.
    #[error("stage {stage} gives {outputs} outputs; a stage read by a later one gives one")]
    SeveralOutputs {
        /// The stage.
        stage: usize,
        /// Its outputs.
        outputs: usize,
    },
    /// A stage read by a later one writes all of the tensor that one reads.
    #[error("stage {stage} computes only part of the tensor it writes, and is read by a later one")]
    Destination {
        /// The stage.
        stage: usize,
    },
    /// Every stage but the last is read by a later one.
    #[error("stage {0} is read by no later stage")]
    Unread(usize),
}

/// Stages that run in one kernel, the last of them, the root, writing its
/// outputs to global memory and each earlier one read by a later one.
#[derive(Clone, Debug)]
pub struct ComputeChain {
    params: IndexVec<ChainParamId, TensorParam>,
    stages: IndexVec<ChainStageId, ChainStage>,
}

impl ComputeChain {
    /// `stages`, in run order, reading `params` and each other as their
    /// inputs say, if every input names an earlier stage or a parameter of
    /// its type, shape and layout, and every stage but the last gives one
    /// output a later stage reads.
    pub fn new(
        params: IndexVec<ChainParamId, TensorParam>,
        stages: Vec<(Arc<ComputeDef>, Vec<ChainInput>)>,
    ) -> Result<Self, ChainError> {
        if stages.is_empty() {
            return Err(ChainError::Empty);
        }
        let stages: IndexVec<ChainStageId, ChainStage> = stages
            .into_iter()
            .map(|(compute, inputs)| ChainStage { compute, inputs: inputs.into_iter().collect() })
            .collect();
        let chain = Self { params, stages };
        for (id, stage) in chain.stages.iter_enumerated() {
            chain.check_inputs(id, stage)?;
        }
        chain.check_read()?;
        Ok(chain)
    }

    /// Fails unless each of `stage`'s inputs is a parameter or an earlier
    /// stage's one output, of the same type, shape and layout.
    fn check_inputs(&self, id: ChainStageId, stage: &ChainStage) -> Result<(), ChainError> {
        let declared = stage.compute.inputs();
        if declared.len() != stage.inputs.len() {
            let (given, expected) = (stage.inputs.len(), declared.len());
            return Err(ChainError::Arity { stage: id.index(), given, expected });
        }
        for ((input, param), &source) in declared.iter_enumerated().zip(stage.inputs.iter()) {
            let read = match source {
                ChainInput::Param(found) => self.params.get(found).cloned().ok_or_else(|| {
                    ChainError::UnknownParam { stage: id.index(), param: found.index() }
                })?,
                ChainInput::Stage(earlier) if earlier < id => self.output_of(earlier)?,
                ChainInput::Stage(later) => {
                    return Err(ChainError::NotEarlier { stage: id.index(), read: later.index() });
                }
            };
            let same =
                (read.dtype, &read.shape, read.layout) == (param.dtype, &param.shape, param.layout);
            if !same {
                return Err(ChainError::Mismatched { stage: id.index(), input: input.index() });
            }
        }
        Ok(())
    }

    /// The one output of `stage` as a tensor a later stage reads.
    fn output_of(&self, stage: ChainStageId) -> Result<TensorParam, ChainError> {
        let compute = &self.stages[stage].compute;
        let [output] = compute.outputs() else {
            let outputs = compute.outputs().len();
            return Err(ChainError::SeveralOutputs { stage: stage.index(), outputs });
        };
        if output.destination.is_some() {
            return Err(ChainError::Destination { stage: stage.index() });
        }
        Ok(TensorParam {
            name: output.name.clone(),
            dtype: output.dtype.get(),
            shape: compute.output_shape().clone(),
            layout: output.layout,
        })
    }

    /// Fails unless every stage but the root is read by a later one.
    fn check_read(&self) -> Result<(), ChainError> {
        let root = self.root();
        let unread = self
            .stages
            .iter_enumerated()
            .map(|(id, _)| id)
            .find(|&id| id != root && self.readers(id).is_empty());
        unread.map_or(Ok(()), |id| Err(ChainError::Unread(id.index())))
    }

    /// The kernel's global inputs.
    pub const fn params(&self) -> &IndexVec<ChainParamId, TensorParam> {
        &self.params
    }

    /// The stages, in run order.
    pub const fn stages(&self) -> &IndexVec<ChainStageId, ChainStage> {
        &self.stages
    }

    /// The last stage, which writes the kernel's outputs.
    pub fn root(&self) -> ChainStageId {
        ChainStageId::new(self.stages.len() - 1)
    }

    /// Each stage and input that reads `stage`'s output, in run order.
    pub fn readers(&self, stage: ChainStageId) -> Vec<(ChainStageId, TensorParamId)> {
        let mut readers = Vec::new();
        for (reader, found) in self.stages.iter_enumerated() {
            for (input, &source) in found.inputs.iter_enumerated() {
                if source == ChainInput::Stage(stage) {
                    readers.push((reader, input));
                }
            }
        }
        readers
    }
}
