//! What runs a graph: the reference interpreter, or the compiler and the
//! GPU runtime on a device opened once.

use crate::args::Backend;
use anyhow::Context;
use ptxc_compiler::{Compilation, CompileError};
use ptxc_core::{DType, Evaluate, HostTensor};
use ptxc_cuda::{Device, DeviceOrdinal, Driver};
use ptxc_graph::Graph;
use ptxc_interp::Interpreter;
use ptxc_program::Program;
use ptxc_runtime::{Executor, load};
use ptxc_target::{SmVersion, preset};

/// A backend ready to run cases.
pub(crate) enum Runner {
    Interp,
    Gpu(Device),
}

impl Runner {
    /// The runner for `backend`, opening GPU 0 for the GPU.
    pub(crate) fn new(backend: Backend) -> anyhow::Result<Self> {
        Ok(match backend {
            Backend::Interp => Self::Interp,
            Backend::Gpu => Self::Gpu(Driver::load()?.device(DeviceOrdinal::new(0))?),
        })
    }

    /// `graph`'s outputs for `inputs`, or why it did not run.
    pub(crate) fn evaluate(
        &self,
        graph: &Graph,
        inputs: &[HostTensor],
    ) -> anyhow::Result<Vec<HostTensor>> {
        match self {
            Self::Interp => Ok(Interpreter::new(graph).evaluate(inputs)?),
            Self::Gpu(device) => on_gpu(device, graph, inputs),
        }
    }
}

/// The element type a graph's kernels would need, if `error` is that ptxc
/// does not generate them.
pub(crate) fn unsupported_dtype(error: &anyhow::Error) -> Option<DType> {
    error.downcast_ref::<CompileError>()?.unsupported_dtype()
}

/// `graph` compiled for `sm_89` and run eagerly on `device`.
fn on_gpu(
    device: &Device,
    graph: &Graph,
    inputs: &[HostTensor],
) -> anyhow::Result<Vec<HostTensor>> {
    let loaded = load(compiled(graph)?, device).context("loading")?;
    Ok(Executor::eager(loaded).evaluate(inputs)?)
}

/// `graph`'s program for `sm_89`.
pub(super) fn compiled(graph: &Graph) -> anyhow::Result<Program> {
    Compilation::from_graph(graph.clone(), preset(SmVersion::SM_89)?)
        .optimize()
        .and_then(|c| c.partition()?.lower()?.schedule()?.emit())
        .context("compiling")
}
