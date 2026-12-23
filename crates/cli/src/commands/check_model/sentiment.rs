//! The fine-tuned BERT-base's accuracy on SST-2's 872 validation sentences,
//! against PyTorch's on the same tokens (D156).

use super::classification::{LabelledSet, check as check_classifier};
use super::tally::TenthsOfAPoint;
use ptxc_testkit::data::{Export, Precision};
use ptxc_testkit::reference::SentenceParts;
use std::num::NonZeroU64;

/// ptxc's accuracy within 0.2 points of PyTorch's: a sentence is 0.115
/// points of 872, so one sentence decided otherwise passes and two fail.
const BOUND: TenthsOfAPoint = TenthsOfAPoint(2);

/// Eight sentences a part, so 872 splits into whole parts.
const SENTENCES: SentenceParts = SentenceParts { batch: NonZeroU64::MIN.saturating_add(7) };

/// Whether the SST-2 BERT in `precision` scores within [`BOUND`] of
/// PyTorch's accuracy.
pub(super) fn check(precision: Precision) -> anyhow::Result<bool> {
    let labels = |part: &std::path::Path| SENTENCES.labels(part);
    let set = LabelledSet {
        name: SENTENCES.name(),
        parts: SENTENCES.parts()?,
        options: SENTENCES.import_options(),
        labels: &labels,
    };
    check_classifier(Export { model: "bert-sst2", precision }, &set, BOUND)
}

#[cfg(test)]
mod tests {
    use super::SENTENCES;

    #[test]
    fn sst2_is_scored_on_its_872_validation_sentences_in_parts_of_8() {
        assert_eq!(SENTENCES.name(), "sst2-validation-872-batch8");
    }
}
