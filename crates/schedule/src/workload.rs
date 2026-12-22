//! `Workload`: what one kernel computes, a stage or a chain of them, the
//! unit a schedule is chosen and tuned for and a record is kept by.

use crate::default::{default_sketch, sketches};
use crate::rule::{RuleError, Sketch};
use ptxc_core::ElementCount;
use ptxc_loop::{
    ComputeChain, ComputeDef, ComputeName, IterKind, LoweredKernel, TensorParam, WorkloadKey,
};
use ptxc_target::Target;
use std::sync::Arc;

/// What one kernel computes.
#[derive(Clone, Debug)]
pub enum Workload {
    /// One stage.
    Stage(Arc<ComputeDef>),
    /// A chain of stages run as one kernel (D142).
    Chain(Arc<ComputeChain>),
}

impl Workload {
    /// The key records find it by.
    pub fn key(&self) -> WorkloadKey {
        match self {
            Self::Stage(compute) => WorkloadKey::of(compute),
            Self::Chain(chain) => WorkloadKey::of_chain(chain),
        }
    }

    /// Its name: the stage's, or the chain's root's.
    pub fn name(&self) -> &ComputeName {
        match self {
            Self::Stage(compute) => compute.name(),
            Self::Chain(chain) => chain.stages()[chain.root()].compute().name(),
        }
    }

    /// The tensors its kernel reads, in its parameters' order.
    pub fn inputs(&self) -> Vec<&TensorParam> {
        match self {
            Self::Stage(compute) => compute.inputs().iter().collect(),
            Self::Chain(chain) => chain.params().iter().collect(),
        }
    }

    /// The most values any of its outputs sums: the product of a stage's
    /// reduction extents, or the largest of its stages'.
    pub fn longest_reduction(&self) -> ElementCount {
        let reduced = |compute: &ComputeDef| {
            let axes = compute.iter_vars().iter().filter(|axis| axis.kind == IterKind::Reduce);
            axes.map(|axis| axis.extent.get()).product::<u64>()
        };
        let longest = match self {
            Self::Stage(compute) => reduced(compute),
            Self::Chain(chain) => {
                chain.stages().iter().map(|stage| reduced(stage.compute())).max().unwrap_or(1)
            }
        };
        ElementCount::new(longest)
    }

    /// Every sketch that schedules it on `target`, the default's first.
    pub fn sketches(&self, target: &Target) -> Vec<Sketch> {
        match self {
            Self::Stage(compute) => {
                let default = default_sketch(compute, target);
                let others = sketches(compute, target)
                    .into_iter()
                    .filter(|sketch| sketch.rule() != default.rule());
                std::iter::once(default.clone()).chain(others).collect()
            }
            Self::Chain(chain) => vec![Sketch::chain(Arc::clone(chain))],
        }
    }

    /// Its kernel under its default schedule for `target`.
    pub fn default_kernel(&self, target: &Target) -> Result<LoweredKernel, RuleError> {
        let sketch = self.sketches(target).swap_remove(0);
        Ok(sketch.sketched(&sketch.default_point(target), target)?.kernel)
    }
}
