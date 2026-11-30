//! Counting a classifier's answers: how many ptxc and a reference get right,
//! and how often the two pick the same class.

use super::score::{ClassId, ScoreError};
use std::fmt;

/// A batch's classes, image by image: the true ones, and ptxc's and the
/// reference's predictions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Answers<'a> {
    /// The classes the images truly are.
    pub(crate) truth: &'a [ClassId],
    /// ptxc's predictions.
    pub(crate) ptxc: &'a [ClassId],
    /// The reference's predictions.
    pub(crate) reference: &'a [ClassId],
}

/// Some of the images counted: `count` of `images`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Share {
    count: u32,
    images: u32,
}

impl Share {
    /// The share in percentage points; none of no images.
    pub(crate) fn points(self) -> f64 {
        if self.images == 0 {
            return 0.0;
        }
        100.0 * f64::from(self.count) / f64::from(self.images)
    }
}

impl fmt::Display for Share {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.2}% ({} of {})", self.points(), self.count, self.images)
    }
}

/// A gap between two top-1 accuracies, in tenths of a percentage point: a
/// thousandth of the images for each tenth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TenthsOfAPoint(pub(crate) u32);

impl fmt::Display for TenthsOfAPoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{} points", self.0 / 10, self.0 % 10)
    }
}

/// The images counted so far: how many each of ptxc and the reference
/// classified correctly, and how many they classified alike.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    images: u32,
    ptxc_right: u32,
    reference_right: u32,
    same: u32,
}

impl Tally {
    /// Counts a batch's answers, which must be one per image each.
    pub(crate) fn add(&mut self, answers: Answers<'_>) -> Result<(), ScoreError> {
        let Answers { truth, ptxc, reference } = answers;
        if ptxc.len() != truth.len() || reference.len() != truth.len() {
            let (truth, ptxc, reference) = (truth.len(), ptxc.len(), reference.len());
            return Err(ScoreError::Counts { truth, ptxc, reference });
        }
        for ((truth, ptxc), reference) in truth.iter().zip(ptxc).zip(reference) {
            self.images += 1;
            self.ptxc_right += u32::from(ptxc == truth);
            self.reference_right += u32::from(reference == truth);
            self.same += u32::from(ptxc == reference);
        }
        Ok(())
    }

    /// How many images have been counted.
    pub(crate) const fn images(&self) -> u32 {
        self.images
    }

    /// ptxc's top-1: the images it classified correctly.
    pub(crate) const fn ptxc_top1(&self) -> Share {
        Share { count: self.ptxc_right, images: self.images }
    }

    /// The reference's top-1.
    pub(crate) const fn reference_top1(&self) -> Share {
        Share { count: self.reference_right, images: self.images }
    }

    /// The images ptxc and the reference put in the same class.
    pub(crate) const fn same_class(&self) -> Share {
        Share { count: self.same, images: self.images }
    }

    /// ptxc's top-1 less the reference's, in percentage points.
    pub(crate) fn top1_difference(&self) -> f64 {
        self.ptxc_top1().points() - self.reference_top1().points()
    }

    /// Whether ptxc's top-1 is within `bound` of the reference's: whether
    /// the counts each gets right differ by at most `bound` thousandths of
    /// the images, in exact integers.
    pub(crate) fn top1_within(&self, bound: TenthsOfAPoint) -> bool {
        let gap = u64::from(self.ptxc_right.abs_diff(self.reference_right));
        gap * 1000 <= u64::from(bound.0) * u64::from(self.images)
    }
}

#[cfg(test)]
mod tests {
    use super::{Answers, Tally, TenthsOfAPoint};
    use crate::commands::check_model::score::{ClassId, ScoreError};
    use ptxc_core::Idx;

    /// Class ids from their positions.
    fn ids(positions: &[usize]) -> Vec<ClassId> {
        positions.iter().map(|&position| ClassId::new(position)).collect()
    }

    /// 1,000 predictions of images all truly in class 0: the first `right`
    /// in class 0, the rest in class 1.
    fn predictions(right: usize) -> Vec<ClassId> {
        (0..1000).map(|image| ClassId::new(usize::from(image >= right))).collect()
    }

    /// A tally of 1,000 images, `ptxc_right` right for ptxc and
    /// `reference_right` for the reference.
    fn tally_of(ptxc_right: usize, reference_right: usize) -> Tally {
        let (ptxc, reference) = (predictions(ptxc_right), predictions(reference_right));
        let mut tally = Tally::default();
        tally.add(Answers { truth: &ids(&[0; 1000]), ptxc: &ptxc, reference: &reference }).unwrap();
        tally
    }

    #[test]
    fn each_image_counts_toward_both_top1s_and_the_agreement() {
        let (truth, ptxc, reference) = (ids(&[1, 2, 3, 4]), ids(&[1, 0, 0, 0]), ids(&[1, 2, 3, 9]));
        let mut tally = Tally::default();

        tally.add(Answers { truth: &truth, ptxc: &ptxc, reference: &reference }).unwrap();

        assert_eq!(tally.ptxc_top1().to_string(), "25.00% (1 of 4)");
        assert_eq!(tally.reference_top1().to_string(), "75.00% (3 of 4)");
        assert_eq!(tally.same_class().to_string(), "25.00% (1 of 4)");
        assert!((tally.top1_difference() + 50.0).abs() < 1e-9);
    }

    #[test]
    fn batches_add_up() {
        let (one, two) = (ids(&[7]), ids(&[7, 8]));
        let mut tally = Tally::default();

        tally.add(Answers { truth: &one, ptxc: &one, reference: &one }).unwrap();
        tally.add(Answers { truth: &two, ptxc: &two, reference: &ids(&[7, 7]) }).unwrap();

        assert_eq!(tally.ptxc_top1().to_string(), "100.00% (3 of 3)");
        assert_eq!(tally.reference_top1().to_string(), "66.67% (2 of 3)");
    }

    #[test]
    fn answers_not_one_per_image_are_an_error() {
        let mut tally = Tally::default();

        let error =
            tally.add(Answers { truth: &ids(&[1, 2]), ptxc: &ids(&[1]), reference: &ids(&[1, 2]) });

        assert_eq!(error, Err(ScoreError::Counts { truth: 2, ptxc: 1, reference: 2 }));
        assert_eq!(tally, Tally::default());
    }

    #[test]
    fn a_top1_gap_of_exactly_the_bound_is_within_it_and_one_image_more_is_not() {
        let bound = TenthsOfAPoint(1);

        assert!(tally_of(765, 765).top1_within(bound));
        assert!(tally_of(765, 766).top1_within(bound));
        assert!(tally_of(766, 765).top1_within(bound));
        assert!(!tally_of(765, 767).top1_within(bound));
        assert!(!tally_of(767, 765).top1_within(bound));
    }

    #[test]
    fn a_wider_bound_allows_a_thousandth_of_the_images_for_each_tenth_of_a_point() {
        let bound = TenthsOfAPoint(2);

        assert!(tally_of(765, 767).top1_within(bound));
        assert!(!tally_of(765, 768).top1_within(bound));
    }

    #[test]
    fn a_bound_reads_in_points() {
        assert_eq!(TenthsOfAPoint(1).to_string(), "0.1 points");
        assert_eq!(TenthsOfAPoint(25).to_string(), "2.5 points");
    }

    #[test]
    fn a_tally_of_no_images_has_counted_none_and_scores_nothing() {
        let tally = Tally::default();

        assert_eq!(tally.images(), 0);
        assert_eq!(tally.ptxc_top1().to_string(), "0.00% (0 of 0)");
    }
}
