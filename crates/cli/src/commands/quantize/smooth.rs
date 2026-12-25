//! `--method smooth-quant`: int8 weight matrices, and what they multiply in
//! int8 too where calibration finds that int8 holds it (D182).

use super::gathering::Gathering;
use super::{calibration_batches, import_options};
use crate::args::QuantizeArgs;
use crate::ui;
use ptxc_core::Evaluate;
use ptxc_graph::{Graph, ValueName};
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::{
    InputPeaks, QuantizeError, RoundingErrors, input_grids, output_peaks, output_rounding_errors,
    smoothable_values, smoothed_model,
};
use std::path::Path;

/// `model` in int8, its grids balanced for the input sets in `calibration`,
/// which executors from `load` run twice: for how large each input of a
/// matrix gets, then for how much the grids that gives lose.
pub(super) fn smooth_quantized<E>(
    args: &QuantizeArgs,
    model: &ModelProto,
    calibration: &Path,
    load: impl Fn(Graph) -> anyhow::Result<E>,
) -> anyhow::Result<ModelProto>
where
    E: Evaluate<Error: Send + Sync + 'static>,
{
    let batches = calibration_batches(calibration)?;
    let options = import_options(args);
    let source = (model, &options);
    let values = smoothable_values(model)?;

    let peaks = Gathering::of(source, values.clone(), |graph, value, name| {
        output_peaks(graph, value, named_after(name, "peaks"))
    })?
    .run(&load, &batches, (InputPeaks::new, InputPeaks::raise))?;
    let mut grids = input_grids(model, &peaks, args.model.parent())?;

    let errors = Gathering::of(source, values, |graph, value, name| {
        let grid = grids.get(name).ok_or_else(|| QuantizeError::UnseenInputs(name.clone()))?;
        output_rounding_errors(graph, (value, grid), named_after(name, "rounding_errors"))
    })?
    .run(&load, &batches, (RoundingErrors::new, RoundingErrors::extend))?;
    let candidates = grids.len();
    grids.retain(|name, _| errors.get(name).is_some_and(RoundingErrors::are_tolerable));

    let quantized = smoothed_model(model, &grids, args.model.parent())?;
    ui::stat("Method", args.method.name());
    ui::stat("Calibration batches", &batches.len().to_string());
    ui::stat("Inputs in int8", &format!("{} of {candidates}", grids.len()));
    Ok(quantized)
}

/// The name of the output that returns `what` of the value `name`.
fn named_after(name: &ValueName, what: &str) -> ValueName {
    ValueName::new(format!("{}_{what}", name.as_str()))
}
