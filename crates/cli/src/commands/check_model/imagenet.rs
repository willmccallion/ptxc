//! ResNet-50's top-1 on D25's 5,000 ImageNet validation images, against
//! PyTorch's on the same preprocessed images.

use super::classification::{LabelledSet, check as check_classifier};
use super::tally::TenthsOfAPoint;
use ptxc_core::Dim;
use ptxc_testkit::data::{Export, Precision};
use ptxc_testkit::reference::{ImageParts, ImageSource};
use std::num::NonZeroU64;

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

/// Whether ResNet-50 in `precision` scores within [`BOUND`] of PyTorch's
/// top-1.
pub(super) fn check(precision: Precision) -> anyhow::Result<bool> {
    let images = images(precision);
    let labels = |part: &std::path::Path| images.labels(part);
    let set = LabelledSet {
        name: images.name(),
        parts: images.parts()?,
        options: images.import_options(),
        labels: &labels,
    };
    check_classifier(Export { model: "resnet50", precision }, &set, BOUND)
}

#[cfg(test)]
mod tests {
    use super::images;
    use ptxc_testkit::data::Precision;

    #[test]
    fn resnet50_is_scored_on_d25_s_5000_images_in_parts_of_100() {
        assert_eq!(images(Precision::F16).name(), "imagenet-val-5000-batch100-f16");
        assert_eq!(images(Precision::F32).name(), "imagenet-val-5000-batch100");
    }
}
