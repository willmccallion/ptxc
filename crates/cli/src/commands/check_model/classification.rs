//! A classifier's top-1 on a labelled set made in parts, against a
//! reference's on the same inputs, and how often the two pick the same
//! class: ResNet-50 on ImageNet (D25) and BERT-base on SST-2 (D156), each
//! against PyTorch or, quantized, against another calibration's model.

use super::score::{scores, top_classes, true_classes};
use super::tally::{Answers, Tally, TenthsOfAPoint};
use crate::ui;
use anyhow::{Context, bail};
use ptxc_core::HostTensor;
use ptxc_onnx::ImportOptions;
use ptxc_runtime::{Eager, Executor};
use ptxc_testkit::data::DataError;
use ptxc_testkit::data::Export;
use ptxc_testkit::reference::{ImageParts, ReferenceError, SentenceParts, Tool, inputs, reference};
use std::path::{Path, PathBuf};

/// A labelled set made in parts.
#[derive(Clone, Copy, Debug)]
pub(super) enum LabelledSet {
    /// Images and their classes.
    Images(ImageParts),
    /// Sentences and their sentiments.
    Sentences(SentenceParts),
}

impl LabelledSet {
    fn name(self) -> String {
        match self {
            Self::Images(images) => images.name(),
            Self::Sentences(sentences) => sentences.name(),
        }
    }

    fn parts(self) -> Result<Vec<PathBuf>, DataError> {
        match self {
            Self::Images(images) => images.parts(),
            Self::Sentences(sentences) => sentences.parts(),
        }
    }

    fn import_options(self) -> ImportOptions {
        match self {
            Self::Images(images) => images.import_options(),
            Self::Sentences(sentences) => sentences.import_options(),
        }
    }

    fn labels(self, part: &Path) -> Result<HostTensor, ReferenceError> {
        match self {
            Self::Images(images) => images.labels(part),
            Self::Sentences(sentences) => sentences.labels(part),
        }
    }
}

/// What a classifier's answers are compared with.
pub(super) enum Reference<'a> {
    /// PyTorch's outputs for the module `export` was exported from, cached
    /// under the ONNX file checked.
    PyTorch(Export),
    /// Another ONNX file of the same classifier, run by ptxc.
    Model(&'a Path),
}

impl Reference<'_> {
    /// The reference's name in the report.
    const fn name(&self) -> &'static str {
        match self {
            Self::PyTorch(_) => "PyTorch",
            Self::Model(_) => "Reference",
        }
    }
}

/// A reference ready to classify a part.
enum Running<'a> {
    PyTorch { export: Export, model: &'a Path },
    Model(Box<Executor<Eager>>),
}

impl Running<'_> {
    fn outputs(&self, inputs: &[HostTensor], part: &Path) -> anyhow::Result<Vec<HostTensor>> {
        match self {
            Self::PyTorch { export, model } => Ok(reference(Tool::PyTorch(*export), model, part)?),
            Self::Model(executor) => Ok(executor.run(inputs)?),
        }
    }
}

/// Whether the ONNX file `model` scores within `bound` of `against`'s
/// top-1 on `set`, scoring part by part as it goes.
pub(super) fn check(
    model: &Path,
    against: &Reference<'_>,
    set: LabelledSet,
    bound: TenthsOfAPoint,
) -> anyhow::Result<bool> {
    ui::header("Inputs", &set.name());
    let parts = set.parts()?;
    let ours = super::executor(model, set.import_options())?;
    let running = match *against {
        Reference::PyTorch(export) => Running::PyTorch { export, model },
        Reference::Model(path) => {
            Running::Model(Box::new(super::executor(path, set.import_options())?))
        }
    };
    let mut tally = Tally::default();
    for part in &parts {
        score_part(&ours, &running, set, part, &mut tally)
            .with_context(|| format!("scoring {}", part.display()))?;
        progress(part, &tally, against.name());
    }
    report(&tally, bound, against.name())
}

/// Counts ptxc's and the reference's predictions for the inputs in `part`.
fn score_part(
    ours: &Executor<Eager>,
    reference: &Running<'_>,
    set: LabelledSet,
    part: &Path,
    tally: &mut Tally,
) -> anyhow::Result<()> {
    let inputs = inputs(part)?;
    let outputs = ours.run(&inputs)?;
    let expected = reference.outputs(&inputs, part)?;
    let (ours, theirs) = (scores(only(&outputs)?)?, scores(only(&expected)?)?);
    let truth = true_classes(&set.labels(part)?, ours.classes)?;
    let ptxc = top_classes(&ours.values, ours.classes)?;
    let reference = top_classes(&theirs.values, theirs.classes)?;
    Ok(tally.add(Answers { truth: &truth, ptxc: &ptxc, reference: &reference })?)
}

/// A classifier's one output, its logits.
fn only(outputs: &[HostTensor]) -> anyhow::Result<&HostTensor> {
    match outputs {
        [logits] => Ok(logits),
        _ => bail!("{} outputs, where a classifier has one", outputs.len()),
    }
}

/// The running scores after `part`, against the reference `name`.
fn progress(part: &Path, tally: &Tally, name: &str) {
    let (ptxc, reference) = (tally.ptxc_top1().points(), tally.reference_top1().points());
    let same = tally.same_class().points();
    let difference = tally.top1_difference();
    let scores =
        format!("ptxc {ptxc:6.2}%   {name} {reference:6.2}%   difference {difference:+.2}");
    let part =
        part.file_name().map_or_else(String::new, |part| part.to_string_lossy().into_owned());
    ui::stat(&part, &format!("{:>5} inputs   {scores}   same class {same:6.2}%", tally.images()));
}

/// Reports the final scores against the reference `name`; whether they are
/// within `bound`.
fn report(tally: &Tally, bound: TenthsOfAPoint, name: &str) -> anyhow::Result<bool> {
    if tally.images() == 0 {
        bail!("no inputs were scored");
    }
    let difference = tally.top1_difference();
    ui::stat("ptxc top-1", &tally.ptxc_top1().to_string());
    ui::stat(&format!("{name} top-1"), &tally.reference_top1().to_string());
    ui::stat("Difference", &format!("{difference:+.2} points, within {bound} to pass"));
    ui::stat("Same class", &tally.same_class().to_string());
    Ok(tally.top1_within(bound))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{Reference, only, report};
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
        assert!(report(&tally_of(765, 766), TenthsOfAPoint(1), "PyTorch").unwrap());
        assert!(!report(&tally_of(765, 767), TenthsOfAPoint(1), "PyTorch").unwrap());
        assert!(report(&tally_of(765, 767), TenthsOfAPoint(2), "PyTorch").unwrap());
    }

    /// ImageNet's set, as ResNet-50 is checked on it, and SST-2's.
    fn sets() -> [super::LabelledSet; 2] {
        [
            super::LabelledSet::Images(crate::commands::check_model::imagenet::images(
                ptxc_testkit::data::Precision::F32,
            )),
            super::LabelledSet::Sentences(crate::commands::check_model::sentiment::SENTENCES),
        ]
    }

    #[test]
    fn each_set_is_named_and_imported_as_its_parts_are() {
        let [images, sentences] = sets();

        assert_eq!(images.name(), "imagenet-val-5000-batch100");
        assert_eq!(sentences.name(), "sst2-validation-872-batch8");
        assert_eq!(images.import_options().symbolic_dims.len(), 1);
        assert_eq!(sentences.import_options().symbolic_dims.len(), 2);
    }

    #[test]
    fn a_set_s_missing_parts_are_named() {
        use ptxc_testkit::reference::{ImageParts, SentenceParts};
        use std::num::NonZeroU64;
        // Sets in parts no command is ever run for, so neither is made.
        let images = ImageParts {
            count: ptxc_core::Dim::new(987_654_300),
            ..crate::commands::check_model::imagenet::images(ptxc_testkit::data::Precision::F32)
        };
        let sentences = SentenceParts { batch: NonZeroU64::new(109).unwrap() };

        for set in [super::LabelledSet::Images(images), super::LabelledSet::Sentences(sentences)] {
            let error = set.parts().unwrap_err();

            assert!(error.to_string().contains(&set.name()), "{error}");
        }
    }

    #[test]
    fn the_report_names_its_reference() {
        let pytorch = Reference::PyTorch(ptxc_testkit::data::Export {
            model: "resnet50",
            precision: ptxc_testkit::data::Precision::F32,
        });

        assert_eq!(pytorch.name(), "PyTorch");
        assert_eq!(Reference::Model(std::path::Path::new("int8.onnx")).name(), "Reference");
    }

    #[test]
    fn a_run_that_scored_no_inputs_is_an_error() {
        let error = report(&Tally::default(), TenthsOfAPoint(1), "PyTorch").unwrap_err();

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
