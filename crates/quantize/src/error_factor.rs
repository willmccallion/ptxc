//! `ErrorFactor`: input moments factored so that rounding a column of
//! weights one input at a time knows its whole error as it goes.

use crate::error::QuantizeError;
use crate::moments::InputMoments;
use ptxc_core::convert::{count_to_f64, f64_to_f32};

/// The share of the moments' mean diagonal added to each diagonal element,
/// as GPTQ dampens its Hessian, so inputs that are always zero, or copies of
/// each other, still leave a factor.
const DAMPING: f64 = 0.01;

/// The products a dot product sums side by side.
const LANES: usize = 8;

/// The upper triangular `V` of damped moments `H = V Vᵀ`, each column over
/// its diagonal element.
///
/// Rounding weights `w` to `q` adds the error `Σⱼ (Vⱼⱼ (w'ⱼ − qⱼ))²`, where
/// `w'ⱼ = wⱼ + Σₖ﹤ⱼ (wₖ − qₖ) Vₖⱼ / Vⱼⱼ`: each weight has a term of its own
/// once those before it are rounded, and the nearest value to `w'ⱼ` is its
/// best.
// NOTE: GPTQ takes the same steps from a factor of `H`'s inverse, by which
// it moves all the weights left after each. Factoring `H` itself backwards
// inverts nothing, and gives the error a rounding ends up with.
pub(crate) struct ErrorFactor {
    inputs: usize,
    /// `Vₖⱼ / Vⱼⱼ` at `[k, j]`, row-major; below the diagonal means nothing.
    ratios: Vec<f32>,
    diagonal: Vec<f32>,
}

impl ErrorFactor {
    /// The factor of `moments`, which fails if they are no sum of `xᵀx`, or
    /// every `x` was zero.
    pub(crate) fn of(moments: &InputMoments) -> Result<Self, QuantizeError> {
        let inputs =
            usize::try_from(moments.inputs().get()).map_err(|_| QuantizeError::TooLarge)?;
        let mut factor = damped(moments.sums(), inputs);
        for column in (0..inputs).rev() {
            eliminate(&mut factor, inputs, column)?;
        }
        let diagonal: Vec<f64> = factor.iter().step_by(inputs + 1).copied().collect();
        let ratios = factor.iter().zip(diagonal.iter().cycle());
        Ok(Self {
            inputs,
            ratios: ratios.map(|(element, diagonal)| f64_to_f32(element / diagonal)).collect(),
            diagonal: diagonal.into_iter().map(f64_to_f32).collect(),
        })
    }

    /// How many inputs the weights have.
    pub(crate) const fn inputs(&self) -> usize {
        self.inputs
    }

    /// `Vⱼⱼ`, by which a miss at weight `input` counts.
    pub(crate) fn weight_of(&self, input: usize) -> f32 {
        self.diagonal[input]
    }

    /// How far a miss of one at weight `input` moves each weight's best
    /// value, for the weights after it.
    pub(crate) fn moves(&self, input: usize) -> &[f32] {
        &self.ratios[input * self.inputs..(input + 1) * self.inputs]
    }
}

/// `sums` with the damping added to its diagonal.
fn damped(sums: &[f32], inputs: usize) -> Vec<f64> {
    let mut damped: Vec<f64> = sums.iter().map(|&sum| f64::from(sum)).collect();
    let total: f64 = damped.iter().step_by(inputs + 1).sum();
    let damping = DAMPING * total / count_to_f64(inputs);
    for element in damped.iter_mut().step_by(inputs + 1) {
        *element += damping;
    }
    damped
}

/// Replaces `column` of the upper triangle of `H` by `V`'s, the columns
/// after it holding `V`'s already.
fn eliminate(factor: &mut [f64], inputs: usize, column: usize) -> Result<(), QuantizeError> {
    let (above, from_row) = factor.split_at_mut(column * inputs);
    let (pivot, after) = from_row[column..inputs].split_at_mut(1);
    let squared = pivot[0] - dot(after, after);
    if squared.is_nan() || squared <= 0.0 {
        return Err(QuantizeError::Moments);
    }
    pivot[0] = squared.sqrt();
    for row in above.chunks_exact_mut(inputs) {
        row[column] = (row[column] - dot(&row[column + 1..], after)) / pivot[0];
    }
    Ok(())
}

/// The sum of the products of `left` and `right`, taken in [`LANES`] sums
/// that a vector unit adds to at once.
fn dot(left: &[f64], right: &[f64]) -> f64 {
    let (left_lanes, left_rest) = left.as_chunks::<LANES>();
    let (right_lanes, right_rest) = right.as_chunks::<LANES>();
    let mut sums = [0.0; LANES];
    for (left, right) in left_lanes.iter().zip(right_lanes) {
        for (sum, (left, right)) in sums.iter_mut().zip(left.iter().zip(right)) {
            *sum += left * right;
        }
    }
    let rest: f64 = left_rest.iter().zip(right_rest).map(|(left, right)| left * right).sum();
    sums.iter().sum::<f64>() + rest
}
