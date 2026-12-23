//! `ptxc check-quantized`: M8's exit check (D153). Two QDQ files of the same
//! classifier, calibrated by ptxc and by ONNX Runtime, both run by ptxc on
//! the classifier's labelled set; it passes if their top-1s are within half
//! a point.

use super::classification::{LabelledSet, Reference, check};
use super::tally::TenthsOfAPoint;
use super::{OUTSIDE_BOUNDS, imagenet, sentiment};
use crate::args::{CheckQuantizedArgs, QuantizedTask};
use crate::ui;
use ptxc_testkit::data::Precision;
use std::process::ExitCode;

/// M8's bound: within 0.5 points of the other calibration's top-1.
const BOUND: TenthsOfAPoint = TenthsOfAPoint(5);

/// The labelled set `task` is scored on, made for f32 inputs, which the
/// QDQ files read.
const fn labelled_set(task: QuantizedTask) -> LabelledSet {
    match task {
        QuantizedTask::Resnet50 => LabelledSet::Images(imagenet::images(Precision::F32)),
        QuantizedTask::BertSst2 => LabelledSet::Sentences(sentiment::SENTENCES),
    }
}

/// Checks `args.model` against `args.reference`, and fails outside the bound.
pub(crate) fn run(args: &CheckQuantizedArgs) -> anyhow::Result<ExitCode> {
    ui::section("Check quantized");
    ui::header("Model", &args.model.display().to_string());
    ui::header("Reference", &args.reference.display().to_string());
    let set = labelled_set(args.task);
    let passed = check(&args.model, &Reference::Model(&args.reference), set, BOUND)?;
    ui::stat("Result", if passed { "PASS" } else { "FAIL" });
    Ok(if passed { ExitCode::SUCCESS } else { ExitCode::from(OUTSIDE_BOUNDS) })
}

#[cfg(test)]
mod tests {
    use super::{QuantizedTask, labelled_set};

    #[test]
    fn each_task_is_scored_on_its_f32_labelled_set() {
        let name = |task| match labelled_set(task) {
            super::LabelledSet::Images(images) => images.name(),
            super::LabelledSet::Sentences(sentences) => sentences.name(),
        };

        assert_eq!(name(QuantizedTask::Resnet50), "imagenet-val-5000-batch100");
        assert_eq!(name(QuantizedTask::BertSst2), "sst2-validation-872-batch8");
    }
}
