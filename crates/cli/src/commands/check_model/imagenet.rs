//! ResNet-50's top-1 on D25's 5,000 ImageNet validation images, against
//! PyTorch's on the same preprocessed images, and how often the two pick the
//! same class.

use super::score::{scores, top_classes, true_classes};
use super::tally::{Answers, Tally, TenthsOfAPoint};
use crate::ui;
use anyhow::{Context, bail};
use ptxc_core::{Dim, HostTensor};
use ptxc_runtime::{Eager, Executor};
use ptxc_testkit::data::{Export, Precision, model};
use ptxc_testkit::reference::{ImageParts, ImageSource, Tool, inputs, reference};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// M4's bound: ptxc's top-1 within 0.1 points of PyTorch's.
const BOUND: TenthsOfAPoint = TenthsOfAPoint(1);

/// 100 images a part: a batch whose working memory, 361 MB in f16, fits an
/// 8 GB GPU. (`NonZeroU64::new(100).unwrap()` is linted even in a constant.)
const BATCH: NonZeroU64 = NonZeroU64::MIN.saturating_add(99);

/// D25's 5,000 validation images, preprocessed for `precision`, in parts of
/// [`BATCH`].
const fn images(precision: Precision) -> ImageParts {
    ImageParts { source: ImageSource::ImageNet, count: Dim::new(5000), batch: BATCH, precision }
}

/// The export checked, its ONNX file, and the images it runs on.
struct Check {
    export: Export,
    model: PathBuf,
    images: ImageParts,
}

/// Whether ResNet-50 in `precision` scores within [`BOUND`] of PyTorch's
/// top-1, scoring part by part as it goes.
pub(super) fn check(precision: Precision) -> anyhow::Result<bool> {
    let export = Export { model: "resnet50", precision };
    let check = Check { export, model: model(export)?, images: images(precision) };
    ui::header("Model", &export.name());
    ui::header("Images", &check.images.name());
    let parts = check.images.parts()?;
    let executor = super::executor(&check.model, check.images.import_options())?;
    let mut tally = Tally::default();
    for part in &parts {
        score_part(&check, &executor, part, &mut tally)
            .with_context(|| format!("scoring {}", part.display()))?;
        progress(part, &tally);
    }
    report(&tally)
}

/// Counts ptxc's and PyTorch's predictions for the images in `part`.
fn score_part(
    check: &Check,
    executor: &Executor<Eager>,
    part: &Path,
    tally: &mut Tally,
) -> anyhow::Result<()> {
    let outputs = executor.run(&inputs(part)?)?;
    let expected = reference(Tool::PyTorch(check.export), &check.model, part)?;
    let (ours, theirs) = (scores(only(&outputs)?)?, scores(only(&expected)?)?);
    let truth = true_classes(&check.images.labels(part)?, ours.classes)?;
    let ptxc = top_classes(&ours.values, ours.classes)?;
    let pytorch = top_classes(&theirs.values, theirs.classes)?;
    Ok(tally.add(Answers { truth: &truth, ptxc: &ptxc, reference: &pytorch })?)
}

/// A classifier's one output, its logits.
fn only(outputs: &[HostTensor]) -> anyhow::Result<&HostTensor> {
    match outputs {
        [logits] => Ok(logits),
        _ => bail!("{} outputs, where ResNet-50 has one", outputs.len()),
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
    ui::stat(&name, &format!("{:>5} images   {scores}   same class {same:6.2}%", tally.images()));
}

/// Reports the final scores; whether they are within [`BOUND`].
fn report(tally: &Tally) -> anyhow::Result<bool> {
    if tally.images() == 0 {
        bail!("no images were scored");
    }
    let difference = tally.top1_difference();
    ui::stat("ptxc top-1", &tally.ptxc_top1().to_string());
    ui::stat("PyTorch top-1", &tally.reference_top1().to_string());
    ui::stat("Difference", &format!("{difference:+.2} points, within {BOUND} to pass"));
    ui::stat("Same class", &tally.same_class().to_string());
    Ok(tally.top1_within(BOUND))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{images, only, report};
    use crate::commands::check_model::score::ClassId;
    use crate::commands::check_model::tally::{Answers, Tally};
    use ptxc_core::{HostTensor, Idx};
    use ptxc_testkit::data::Precision;

    /// A tally of 1,000 images all truly in class 0, of which ptxc gets
    /// `ptxc_right` right and PyTorch `pytorch_right`.
    fn tally_of(ptxc_right: usize, pytorch_right: usize) -> Tally {
        let predictions = |right: usize| -> Vec<ClassId> {
            (0..1000).map(|image| ClassId::new(usize::from(image >= right))).collect()
        };
        let (truth, ptxc, pytorch) =
            (predictions(1000), predictions(ptxc_right), predictions(pytorch_right));
        let mut tally = Tally::default();
        tally.add(Answers { truth: &truth, ptxc: &ptxc, reference: &pytorch }).unwrap();
        tally
    }

    #[test]
    fn resnet50_is_scored_on_d25_s_5000_images_in_parts_of_100() {
        assert_eq!(images(Precision::F16).name(), "imagenet-val-5000-batch100-f16");
        assert_eq!(images(Precision::F32).name(), "imagenet-val-5000-batch100");
    }

    #[test]
    fn the_report_passes_within_a_tenth_of_a_point_and_fails_beyond_it() {
        assert!(report(&tally_of(765, 766)).unwrap());
        assert!(!report(&tally_of(765, 767)).unwrap());
    }

    #[test]
    fn a_run_that_scored_no_images_is_an_error() {
        let error = report(&Tally::default()).unwrap_err();

        assert_eq!(error.to_string(), "no images were scored");
    }

    #[test]
    fn a_classifier_has_exactly_one_output() {
        let logits = HostTensor::vector(vec![1.0_f32].into());

        assert!(only(std::slice::from_ref(&logits)).is_ok());
        let two = only(&[logits.clone(), logits]).unwrap_err();
        assert_eq!(two.to_string(), "2 outputs, where ResNet-50 has one");
    }
}
