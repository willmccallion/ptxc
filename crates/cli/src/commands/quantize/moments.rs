//! The moments int4 weights are rounded for: the imported model made to
//! return those of each value its matrices multiply, summed over the
//! calibration batches.

use super::observe::{named_value, read_batch};
use anyhow::Context;
use ptxc_core::Evaluate;
use ptxc_graph::{Graph, ValueName};
use ptxc_onnx::{ImportOptions, import_model_proto};
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::{InputMoments, multiplied_values, output_moments};
use std::collections::HashMap;
use std::path::PathBuf;

/// The outputs of a graph that are moments: those after its model's own.
pub(super) struct MomentOutputs {
    own_outputs: usize,
    /// The value each is of, in order.
    multiplied: Vec<ValueName>,
}

/// `model`, imported with `options`, returning the moments of each value
/// that int4 weights multiply.
pub(super) fn moments_graph(
    model: &ModelProto,
    options: &ImportOptions,
) -> anyhow::Result<(Graph, MomentOutputs)> {
    let mut graph = import_model_proto(model, options).context("importing the model")?;
    let own_outputs = graph.outputs().len();
    let multiplied = multiplied_values(model)?;
    for name in &multiplied {
        let value = named_value(&graph, name)?;
        let moments = ValueName::new(format!("{}_moments", name.as_str()));
        output_moments(&mut graph, value, moments)?;
    }
    Ok((graph, MomentOutputs { own_outputs, multiplied }))
}

impl MomentOutputs {
    /// Each value's moments over all `batches`, run by `executor`.
    pub(super) fn gather<E>(
        &self,
        executor: &mut E,
        batches: &[PathBuf],
    ) -> anyhow::Result<HashMap<ValueName, InputMoments>>
    where
        E: Evaluate<Error: Send + Sync + 'static>,
    {
        let mut moments = HashMap::new();
        for batch in batches {
            let outputs =
                executor.evaluate(&read_batch(batch)?).context("running a calibration batch")?;
            for (name, sums) in
                self.multiplied.iter().zip(outputs.into_iter().skip(self.own_outputs))
            {
                count_in(&mut moments, name, InputMoments::new(sums)?)?;
            }
        }
        Ok(moments)
    }
}

/// Adds a batch's moments of the value `name` to those of the batches
/// before.
fn count_in(
    moments: &mut HashMap<ValueName, InputMoments>,
    name: &ValueName,
    of_batch: InputMoments,
) -> anyhow::Result<()> {
    if let Some(so_far) = moments.get_mut(name) {
        so_far.add(&of_batch)?;
    } else {
        let _ = moments.insert(name.clone(), of_batch);
    }
    Ok(())
}
