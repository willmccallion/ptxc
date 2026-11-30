//! Scoring a classifier's outputs: the class each image is predicted to be,
//! from its row of scores, and the class it truly is.

use ptxc_core::{DType, HostTensor, Idx, TensorData};
use std::fmt;
use std::num::NonZeroUsize;

ptxc_core::define_index!(
    /// An ImageNet class: an index into its 1,000 classes, in torchvision's
    /// order.
    pub(crate) ClassId
);

/// Why a batch cannot be scored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ScoreError {
    /// The logits are not a row of class scores per image.
    Logits {
        /// Their extents.
        dims: Vec<u64>,
    },
    /// The logits are not floats.
    NotFloat(DType),
    /// The labels are not `i64` class numbers.
    NotLabels(DType),
    /// A label names no class.
    NotAClass {
        /// The label.
        label: i64,
        /// How many classes there are.
        classes: usize,
    },
    /// A batch's true classes and predictions are not one per image each.
    Counts {
        /// How many true classes there are.
        truth: usize,
        /// How many classes ptxc predicted.
        ptxc: usize,
        /// How many the reference predicted.
        reference: usize,
    },
    /// The scores do not divide into whole rows of `classes`.
    Ragged {
        /// How many scores there are.
        scores: usize,
        /// How many classes each row should hold.
        classes: usize,
    },
    /// An image's row holds a NaN, so it has no highest score.
    NotANumber {
        /// The image's position in the batch.
        image: usize,
    },
}

impl fmt::Display for ScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ragged { scores, classes } => {
                write!(f, "{scores} scores are not whole rows of {classes} classes")
            }
            Self::NotANumber { image } => write!(f, "image {image}'s scores include NaN"),
            Self::Logits { dims } => {
                write!(f, "logits of extents {dims:?} are not a row of class scores per image")
            }
            Self::NotFloat(dtype) => write!(f, "logits of type {dtype:?} are not floats"),
            Self::NotLabels(dtype) => write!(f, "labels of type {dtype:?} are not i64 classes"),
            Self::NotAClass { label, classes } => {
                write!(f, "label {label} is not one of the {classes} classes")
            }
            Self::Counts { truth, ptxc, reference } => write!(
                f,
                "{truth} true classes, but {ptxc} predicted by ptxc and {reference} by the reference"
            ),
        }
    }
}

impl std::error::Error for ScoreError {}

/// A batch's scores: one row of `classes` per image, row after row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Scores {
    /// The scores.
    pub(crate) values: Vec<f32>,
    /// How many classes each row scores.
    pub(crate) classes: NonZeroUsize,
}

/// A batch's logits, `[images, classes]`, as `f32` scores. f16 widens to
/// f32 exactly, so the highest score stays the highest.
pub(crate) fn scores(logits: &HostTensor) -> Result<Scores, ScoreError> {
    let dims: Vec<u64> = logits.shape().dims().iter().map(|dim| dim.get()).collect();
    let row = match dims.as_slice() {
        [_, row] => usize::try_from(*row).ok().and_then(NonZeroUsize::new),
        _ => None,
    };
    let Some(classes) = row else {
        return Err(ScoreError::Logits { dims });
    };
    let values = match logits.data() {
        TensorData::F32(values) => values.clone(),
        TensorData::F16(values) => values.iter().map(|value| value.to_f32()).collect(),
        other => return Err(ScoreError::NotFloat(other.dtype())),
    };
    Ok(Scores { values, classes })
}

/// The true classes a batch's labels hold, each one of `classes`.
pub(crate) fn true_classes(
    labels: &HostTensor,
    classes: NonZeroUsize,
) -> Result<Vec<ClassId>, ScoreError> {
    let TensorData::I64(values) = labels.data() else {
        return Err(ScoreError::NotLabels(labels.dtype()));
    };
    values
        .iter()
        .map(|&label| match usize::try_from(label) {
            Ok(class) if class < classes.get() => Ok(ClassId::new(class)),
            _ => Err(ScoreError::NotAClass { label, classes: classes.get() }),
        })
        .collect()
}

/// Each image's predicted class: the position of the highest score in its
/// row, the first of them if several tie, as PyTorch's `argmax` picks.
///
/// `scores` holds one row per image, each `classes` long, one after another.
pub(crate) fn top_classes(
    scores: &[f32],
    classes: NonZeroUsize,
) -> Result<Vec<ClassId>, ScoreError> {
    let row_length = classes.get();
    if !scores.len().is_multiple_of(row_length) {
        return Err(ScoreError::Ragged { scores: scores.len(), classes: row_length });
    }
    scores
        .chunks_exact(row_length)
        .enumerate()
        .map(|(image, row)| top_class(row).ok_or(ScoreError::NotANumber { image }))
        .collect()
}

/// The position of the first of `row`'s highest scores; `None` if any score
/// is NaN, which compares neither above nor below the others.
fn top_class(row: &[f32]) -> Option<ClassId> {
    let mut best: Option<(usize, f32)> = None;
    for (position, &score) in row.iter().enumerate() {
        if score.is_nan() {
            return None;
        }
        if best.is_none_or(|(_, highest)| score > highest) {
            best = Some((position, score));
        }
    }
    best.map(|(position, _)| ClassId::new(position))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{ClassId, ScoreError, Scores, scores, top_classes, true_classes};
    use ptxc_core::float::F16;
    use ptxc_core::{DType, Dim, HostTensor, Idx, Shape, TensorData};
    use std::num::NonZeroUsize;

    /// `n` classes per row.
    fn classes(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    /// Class ids from their positions.
    fn ids(positions: &[usize]) -> Vec<ClassId> {
        positions.iter().map(|&position| ClassId::new(position)).collect()
    }

    #[test]
    fn each_image_s_class_is_the_position_of_its_highest_score() {
        let scores = [0.1, 0.7, 0.2, 0.9, -1.0, 0.0];

        assert_eq!(top_classes(&scores, classes(3)), Ok(ids(&[1, 0])));
    }

    #[test]
    fn a_tie_goes_to_the_first_highest_score_as_pytorch_s_argmax() {
        let scores = [0.5, 0.5, 0.1];

        assert_eq!(top_classes(&scores, classes(3)), Ok(ids(&[0])));
    }

    #[test]
    fn a_row_of_negative_scores_still_picks_its_highest() {
        let scores = [-3.0, -1.0, -2.0];

        assert_eq!(top_classes(&scores, classes(3)), Ok(ids(&[1])));
    }

    #[test]
    fn infinities_compare_as_the_extremes() {
        let scores = [f32::NEG_INFINITY, 1.0e30, f32::INFINITY];

        assert_eq!(top_classes(&scores, classes(3)), Ok(ids(&[2])));
    }

    #[test]
    fn a_nan_score_is_an_error_naming_its_image() {
        let scores = [0.0, 1.0, 2.0, 0.0, f32::NAN, 2.0];

        assert_eq!(top_classes(&scores, classes(3)), Err(ScoreError::NotANumber { image: 1 }));
    }

    #[test]
    fn scores_that_do_not_fill_whole_rows_are_an_error() {
        let scores = [0.0; 5];

        let error = top_classes(&scores, classes(3)).unwrap_err();

        assert_eq!(error, ScoreError::Ragged { scores: 5, classes: 3 });
        assert_eq!(error.to_string(), "5 scores are not whole rows of 3 classes");
    }

    #[test]
    fn no_images_give_no_classes() {
        assert_eq!(top_classes(&[], classes(1000)), Ok(Vec::new()));
    }

    /// A tensor of `dims` holding `data`.
    fn tensor(dims: &[u64], data: impl Into<TensorData>) -> HostTensor {
        let shape = Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
        HostTensor::new(shape, data.into()).unwrap()
    }

    #[test]
    fn f16_logits_widen_to_f32_scores_row_by_row() {
        let halves: Vec<F16> = [0.5, -2.0, 7.25, 1.0].iter().map(|&x| F16::from_f32(x)).collect();

        let widened = scores(&tensor(&[2, 2], halves));

        assert_eq!(widened, Ok(Scores { values: vec![0.5, -2.0, 7.25, 1.0], classes: classes(2) }));
    }

    #[test]
    fn logits_not_a_row_of_scores_per_image_are_an_error() {
        let flat = tensor(&[4], vec![0.0_f32; 4]);
        let classless = tensor(&[4, 0], Vec::<f32>::new());

        assert_eq!(scores(&flat), Err(ScoreError::Logits { dims: vec![4] }));
        assert_eq!(scores(&classless), Err(ScoreError::Logits { dims: vec![4, 0] }));
    }

    #[test]
    fn integer_logits_are_not_scores() {
        let integers = tensor(&[1, 2], vec![1_i64, 2]);

        assert_eq!(scores(&integers), Err(ScoreError::NotFloat(DType::I64)));
    }

    #[test]
    fn labels_are_classes_when_each_is_one_of_them() {
        let labels = tensor(&[3], vec![0_i64, 999, 41]);

        assert_eq!(true_classes(&labels, classes(1000)), Ok(ids(&[0, 999, 41])));
    }

    #[test]
    fn a_label_outside_the_classes_is_an_error() {
        for label in [-1_i64, 1000] {
            let labels = tensor(&[2], vec![5_i64, label]);

            let error = true_classes(&labels, classes(1000));

            assert_eq!(error, Err(ScoreError::NotAClass { label, classes: 1000 }));
        }
    }

    #[test]
    fn labels_that_are_not_i64_are_an_error() {
        let labels = tensor(&[1], vec![1.0_f32]);

        assert_eq!(true_classes(&labels, classes(10)), Err(ScoreError::NotLabels(DType::F32)));
    }
}
