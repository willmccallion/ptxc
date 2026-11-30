//! BERT-base's outputs, its final hidden states and pooled output, on 256
//! fixed sequences, against PyTorch's within the tolerance of their type
//! (TESTING.md).

use crate::ui;
use ptxc_core::Dim;
use ptxc_testkit::data::Precision;
use ptxc_testkit::models::bert_base_against_pytorch;

/// How many sequences BERT-base is checked on, as one batch.
const SEQUENCES: Dim = Dim::new(256);

/// Whether BERT-base in `precision` matches PyTorch's outputs on its
/// [`SEQUENCES`].
pub(super) fn check(precision: Precision) -> anyhow::Result<bool> {
    let check = bert_base_against_pytorch(precision, SEQUENCES);
    ui::header("Model", &check.export.name());
    ui::header("Inputs", &check.inputs.name());
    let path = check.model()?;
    let run = check.reference_run()?;
    let executor = super::executor(&path, check.inputs.import_options())?;
    let outputs = executor.run(&run.inputs)?;
    let compared = check.compare(&outputs, &run.outputs);
    let outcome = compared.as_ref().map_or_else(ToString::to_string, |()| {
        format!("{} within tolerance of PyTorch's", outputs.len())
    });
    ui::stat("Outputs", &outcome);
    Ok(compared.is_ok())
}
