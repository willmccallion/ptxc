//! What a model's run gives of the values its weight matrices multiply: a
//! new output of the imported model for each, computed on the GPU beside it.

use super::observe::{named_value, read_batch};
use anyhow::Context;
use ptxc_core::{Evaluate, HostTensor};
use ptxc_graph::{Graph, ValueId, ValueName};
use ptxc_onnx::{ImportOptions, import_model_proto};
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::QuantizeError;
use std::collections::HashMap;
use std::path::PathBuf;

/// Parses a new output of one run.
type Read<T> = fn(HostTensor) -> Result<T, QuantizeError>;

/// Adds what another batch gave to what those before it did.
type Merge<T> = fn(&mut T, &T) -> Result<(), QuantizeError>;

/// A graph that returns something of each of some values, in outputs after
/// its model's own.
pub(super) struct Gathering {
    graph: Graph,
    own_outputs: usize,
    /// The value each new output is of, in order.
    values: Vec<ValueName>,
}

impl Gathering {
    /// `model`, imported with `options`, with the output that `add_output`
    /// adds for each of `values`.
    pub(super) fn of(
        (model, options): (&ModelProto, &ImportOptions),
        values: Vec<ValueName>,
        add_output: impl Fn(&mut Graph, ValueId, &ValueName) -> Result<(), QuantizeError>,
    ) -> anyhow::Result<Self> {
        let mut graph = import_model_proto(model, options).context("importing the model")?;
        let own_outputs = graph.outputs().len();
        for name in &values {
            let value = named_value(&graph, name)?;
            add_output(&mut graph, value, name)?;
        }
        Ok(Self { graph, own_outputs, values })
    }

    /// What `read` finds in each value's new output, those of every batch in
    /// `batches` put together by `merge`. An executor from `load` runs them.
    pub(super) fn run<E, T>(
        self,
        load: impl FnOnce(Graph) -> anyhow::Result<E>,
        batches: &[PathBuf],
        (read, merge): (Read<T>, Merge<T>),
    ) -> anyhow::Result<HashMap<ValueName, T>>
    where
        E: Evaluate<Error: Send + Sync + 'static>,
    {
        let mut executor = load(self.graph)?;
        let mut gathered: HashMap<ValueName, T> = HashMap::new();
        for batch in batches {
            let outputs =
                executor.evaluate(&read_batch(batch)?).context("running a calibration batch")?;
            for (name, output) in self.values.iter().zip(outputs.into_iter().skip(self.own_outputs))
            {
                let of_batch = read(output)?;
                match gathered.get_mut(name) {
                    Some(so_far) => merge(so_far, &of_batch)?,
                    None => drop(gathered.insert(name.clone(), of_batch)),
                }
            }
        }
        Ok(gathered)
    }
}
