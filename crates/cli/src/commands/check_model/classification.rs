//! A classifier's top-1 on a labelled set made in parts, against PyTorch's
//! on the same inputs, and how often the two pick the same class: ResNet-50
//! on ImageNet (D25) and BERT-base on SST-2 (D156).

use super::score::{scores, top_classes, true_classes};
use super::tally::{Answers, Tally, TenthsOfAPoint};
use crate::ui;
use anyhow::{Context, bail};
use ptxc_core::HostTensor;
use ptxc_onnx::ImportOptions;
use ptxc_runtime::{Eager, Executor};
use ptxc_testkit::data::{Export, model};
use ptxc_testkit::reference::{ReferenceError, Tool, inputs, reference};
use std::path::{Path, PathBuf};

/// A labelled set's parts and how to read them.
pub(super) struct LabelledSet<'a> {
    /// The set's name, for the report.
    pub(super) name: String,
    /// Each part's directory, in order.
    pub(super) parts: Vec<PathBuf>,
    /// How the model is imported to run a part.
    pub(super) options: ImportOptions,
    /// The true class of each input in a part.
    pub(super) labels: &'a dyn Fn(&Path) -> Result<HostTensor, ReferenceError>,
}

/// Whether `export` scores within `bound` of PyTorch's top-1 on `set`,
/// scoring part by part as it goes.
pub(super) fn check(
    export: Export,
    set: &LabelledSet<'_>,
    bound: TenthsOfAPoint,
) -> anyhow::Result<bool> {
    let path = model(export)?;
    ui::header("Model", &export.name());
    ui::header("Inputs", &set.name);
    let executor = super::executor(&path, set.options.clone())?;
    let mut tally = Tally::default();
    for part in &set.parts {
        score_part(export, &path, &executor, set, part, &mut tally)
            .with_context(|| format!("scoring {}", part.display()))?;
        progress(part, &tally);
    }
    report(&tally, bound)
}

/// Counts ptxc's and PyTorch's predictions for the inputs in `part`.
fn score_part(
    export: Export,
    path: &Path,
    executor: &Executor<Eager>,
    set: &LabelledSet<'_>,
    part: &Path,
    tally: &mut Tally,
) -> anyhow::Result<()> {
    let outputs = executor.run(&inputs(part)?)?;
    let expected = reference(Tool::PyTorch(export), path, part)?;
    let (ours, theirs) = (scores(only(&outputs)?)?, scores(only(&expected)?)?);
    let truth = true_classes(&(set.labels)(part)?, ours.classes)?;
    let ptxc = top_classes(&ours.values, ours.classes)?;
    let pytorch = top_classes(&theirs.values, theirs.classes)?;
    Ok(tally.add(Answers { truth: &truth, ptxc: &ptxc, reference: &pytorch })?)
}

/// A classifier's one output, its logits.
fn only(outputs: &[HostTensor]) -> anyhow::Result<&HostTensor> {
    match outputs {
        [logits] => Ok(logits),
        _ => bail!("{} outputs, where a classifier has one", outputs.len()),
    }
}

/// The running scores after `part`.
fn progress(part: &Path, tally: &Tally) {
    let (ptxc, pytorch) = (tally.ptxc_top1().points(), tally.reference_top1().points());
    let name =
        part.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let same = tally.same_class().points();
    let difference = tally.top1_difference();
    let scores = format!("ptxc {ptxc:6.2}%   PyTorch {pytorch:6.2}%   difference {difference:+.2}");
    ui::stat(&name, &format!("{:>5} inputs   {scores}   same class {same:6.2}%", tally.images()));
}

/// Reports the final scores; whether they are within `bound`.
fn report(tally: &Tally, bound: TenthsOfAPoint) -> anyhow::Result<bool> {
    if tally.images() == 0 {
        bail!("no inputs were scored");
    }
    let difference = tally.top1_difference();
    ui::stat("ptxc top-1", &tally.ptxc_top1().to_string());
    ui::stat("PyTorch top-1", &tally.reference_top1().to_string());
    ui::stat("Difference", &format!("{difference:+.2} points, within {bound} to pass"));
    ui::stat("Same class", &tally.same_class().to_string());
    Ok(tally.top1_within(bound))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{only, report};
    use crate::commands::check_model::score::ClassId;
    use crate::commands::check_model::tally::{Answers, Tally, TenthsOfAPoint};
    use ptxc_core::{HostTensor, Idx};

    /// A tally of 1,000 inputs all truly in class 0, of which ptxc gets
    /// `ptxc_right` right and PyTorch `pytorch_right`.
    fn tally_of(ptxc_right: usize, pytorch_right: usize) -> Tally {
        let predictions = |right: usize| -> Vec<ClassId> {
            (0..1000).map(|input| ClassId::new(usize::from(input >= right))).collect()
        };
        let (truth, ptxc, pytorch) =
            (predictions(1000), predictions(ptxc_right), predictions(pytorch_right));
        let mut tally = Tally::default();
        tally.add(Answers { truth: &truth, ptxc: &ptxc, reference: &pytorch }).unwrap();
        tally
    }

    #[test]
    fn the_report_passes_within_its_bound_and_fails_beyond_it() {
        assert!(report(&tally_of(765, 766), TenthsOfAPoint(1)).unwrap());
        assert!(!report(&tally_of(765, 767), TenthsOfAPoint(1)).unwrap());
        assert!(report(&tally_of(765, 767), TenthsOfAPoint(2)).unwrap());
    }

    #[test]
    fn a_run_that_scored_no_inputs_is_an_error() {
        let error = report(&Tally::default(), TenthsOfAPoint(1)).unwrap_err();

        assert_eq!(error.to_string(), "no inputs were scored");
    }

    #[test]
    fn a_classifier_has_exactly_one_output() {
        let logits = HostTensor::vector(vec![1.0_f32].into());

        assert!(only(std::slice::from_ref(&logits)).is_ok());
        let two = only(&[logits.clone(), logits]).unwrap_err();
        assert_eq!(two.to_string(), "2 outputs, where a classifier has one");
    }
}
