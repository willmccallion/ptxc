//! `BlockRounding`: a block of weights that share a scale, rounded to int4
//! on the scale of least error.

use crate::error_factor::ErrorFactor;
use crate::weights::representable;
use ptxc_core::{DType, Scale};

/// How many scales are tried for a block, the first clipping nothing.
const CANDIDATES: u8 = 9;

/// What each further candidate takes off the widest scale. A narrower grid
/// clips a block's largest weights and rounds the others finer.
const SHRINK: f32 = 0.05;

/// The largest and smallest int4, as floats.
const LARGEST: f32 = 7.0;
const SMALLEST: f32 = -8.0;

/// Where a block's weights stand among their output channel's.
#[derive(Clone, Copy)]
pub(crate) struct BlockPlace<'f> {
    pub(crate) factor: &'f ErrorFactor,
    /// The input of the block's first weight.
    pub(crate) start: usize,
}

/// A block of weights on a scale.
pub(crate) struct BlockRounding {
    pub(crate) scale: f32,
    /// The rounded weights, whole numbers of the scale.
    pub(crate) values: Vec<f32>,
    /// What the block adds to its channel's squared error.
    error: f32,
}

impl BlockRounding {
    /// The rounding of `weights` with least error, on a scale `dtype` holds.
    /// `targets` are their best values after the blocks rounded before.
    // NOTE: GPTQ picks a block's scale by its weights' own errors, before
    // rounding them. Rounding on every candidate also counts what each
    // weight makes up for within the block, so the errors compared are those
    // the block ends up with.
    pub(crate) fn best(
        weights: &[f32],
        targets: &[f32],
        place: BlockPlace<'_>,
        dtype: DType,
    ) -> Self {
        let widest = widest_scale(targets);
        let on_candidate = |step: u8| {
            let scale = SHRINK.mul_add(-f32::from(step), 1.0) * widest;
            Self::on_scale(representable(Scale::new(scale), dtype).get(), weights, targets, place)
        };
        (1..CANDIDATES)
            .map(on_candidate)
            .fold(on_candidate(0), |best, next| if next.error < best.error { next } else { best })
    }

    /// `weights` rounded on `scale`, each miss moving the targets after it.
    fn on_scale(scale: f32, weights: &[f32], targets: &[f32], place: BlockPlace<'_>) -> Self {
        let end = place.start + weights.len();
        let mut values = targets.to_vec();
        let mut error = 0.0;
        for (offset, weight) in weights.iter().enumerate() {
            let input = place.start + offset;
            let (rounded, ahead) = values[offset..].split_at_mut(1);
            let target = rounded[0];
            rounded[0] = nearest(target, scale);
            error += (place.factor.weight_of(input) * (target - rounded[0])).powi(2);
            make_up_for(weight - rounded[0], &place.factor.moves(input)[input + 1..end], ahead);
        }
        Self { scale, values, error }
    }
}

/// Moves the `targets` of the weights after one that was rounded `miss`
/// too low, each as far as `moves` says.
pub(crate) fn make_up_for(miss: f32, moves: &[f32], targets: &mut [f32]) {
    for (target, moved) in targets.iter_mut().zip(moves) {
        *target += miss * moved;
    }
}

/// The least scale whose grid spans `targets`, or one if they are all zero.
fn widest_scale(targets: &[f32]) -> f32 {
    let spanning = |target: &f32| (target / LARGEST).max(target / SMALLEST);
    let scale = targets.iter().map(spanning).fold(0.0, f32::max);
    if scale < f32::MIN_POSITIVE { 1.0 } else { scale }
}

/// The value nearest `target` that int4 holds on `scale`.
fn nearest(target: f32, scale: f32) -> f32 {
    (target / scale).round_ties_even().clamp(SMALLEST, LARGEST) * scale
}
