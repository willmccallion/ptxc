//! Observing a model's activations: the imported model compiled with each
//! activation a quantized product reads as an extra output, run on GPU 0.

use anyhow::Context;
use ptxc_compiler::Compilation;
use ptxc_core::{HostTensor, Idx, TensorData};
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_graph::{Graph, GraphInputIndex, GraphOutputIndex, ValueDef, ValueId, ValueName};
use ptxc_onnx::{ImportOptions, import_model_proto};
use ptxc_onnx_proto::ModelProto;
use ptxc_program::Program;
use ptxc_quantize::{Calibrator, Sites};
use ptxc_runtime::{Eager, Executor, load};
use ptxc_target::{SmVersion, preset};
use std::path::Path;

/// Where a run holds an activation's values.
#[derive(Clone, Copy, Debug)]
enum Place {
    /// It is a graph input, so the batch holds it.
    Input(GraphInputIndex),
    /// It is among the run's outputs.
    Output(GraphOutputIndex),
}

/// The model compiled to return the activations it quantizes.
pub(super) struct Observer {
    executor: Executor<Eager>,
    activations: Vec<ValueName>,
    places: Vec<Place>,
}

impl Observer {
    /// `model`, imported with `options`, compiled to also return each
    /// activation of `sites`, and loaded onto GPU 0.
    pub(super) fn new(
        model: &ModelProto,
        sites: &Sites,
        options: &ImportOptions,
    ) -> anyhow::Result<Self> {
        let mut graph = import_model_proto(model, options).context("importing the model")?;
        let activations = sites.activations().to_vec();
        let places = activations
            .iter()
            .map(|name| place(&mut graph, name))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self { executor: load_on_gpu(graph)?, activations, places })
    }

    /// The activations observed, in the order calibrators are passed.
    pub(super) fn activations(&self) -> &[ValueName] {
        &self.activations
    }

    /// Runs the batch `inputs` and folds each activation's values into its
    /// calibrator, in `activations` order.
    pub(super) fn observe(
        &self,
        inputs: &[HostTensor],
        calibrators: &mut [impl Calibrator],
    ) -> anyhow::Result<()> {
        let outputs = self.executor.run(inputs).context("running a calibration batch")?;
        for ((name, place), calibrator) in
            self.activations.iter().zip(&self.places).zip(calibrators)
        {
            let tensor = match *place {
                Place::Input(index) => inputs.get(index.index()),
                Place::Output(index) => outputs.get(index.index()),
            }
            .with_context(|| format!("the run returned no {}", name.as_str()))?;
            let TensorData::F32(values) = tensor.data() else {
                anyhow::bail!(
                    "{} is {:?}; ptxc calibrates f32 models",
                    name.as_str(),
                    tensor.dtype()
                );
            };
            calibrator.observe(values);
        }
        Ok(())
    }
}

/// Where a run of `graph` will hold the activation `name`, made an output
/// of the graph if it is not one.
fn place(graph: &mut Graph, name: &ValueName) -> anyhow::Result<Place> {
    let value = named_value(graph, name)?;
    match graph.value(value).def() {
        ValueDef::Input(index) => return Ok(Place::Input(index)),
        ValueDef::Constant(_) => anyhow::bail!("{} is a constant once imported", name.as_str()),
        ValueDef::Output { .. } => {}
    }
    if let Some((index, _)) =
        graph.outputs().iter_enumerated().find(|&(_, &output)| output == value)
    {
        return Ok(Place::Output(index));
    }
    Ok(Place::Output(graph.rewriter().add_output(value)?))
}

/// The live value import named `name`.
pub(super) fn named_value(graph: &Graph, name: &ValueName) -> anyhow::Result<ValueId> {
    graph
        .values()
        .find(|(id, value)| value.name() == Some(name) && graph.is_live(*id))
        .map(|(id, _)| id)
        .with_context(|| format!("the imported model has no value {}", name.as_str()))
}

/// The input tensors of the calibration batch in the directory `batch`.
pub(super) fn read_batch(batch: &Path) -> anyhow::Result<Vec<HostTensor>> {
    ptxc_testkit::reference::inputs(batch).with_context(|| format!("reading {}", batch.display()))
}

/// `graph` compiled and loaded onto GPU 0.
pub(super) fn load_on_gpu(graph: Graph) -> anyhow::Result<Executor<Eager>> {
    let program = compile(graph)?;
    let device = Driver::load()?.device(DeviceOrdinal::new(0))?;
    Ok(Executor::eager(load(program, &device)?))
}

/// `graph` compiled for the GPU it is loaded onto.
pub(super) fn compile(graph: Graph) -> anyhow::Result<Program> {
    let target = preset(SmVersion::SM_89)?;
    Compilation::from_graph(graph, target)
        .optimize()
        .and_then(|optimized| optimized.partition()?.lower()?.schedule()?.emit())
        .context("compiling the model to observe its activations")
}
