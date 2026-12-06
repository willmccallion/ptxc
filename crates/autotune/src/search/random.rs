//! Random search: uniform over each knob's domain, skipping points already
//! measured.

use super::rng::Rng;
use super::strategy::{Measured, SearchStrategy, fresh_random, measured_points};
use ptxc_schedule::{Point, SearchSpace};

/// The draws a proposal makes for each point it asks for, so a space
/// nearly measured out still ends.
const ATTEMPTS_PER_POINT: usize = 64;

/// Uniform random search from a seed.
#[derive(Clone, Debug)]
pub struct RandomSearch {
    rng: Rng,
}

impl RandomSearch {
    /// The search from `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { rng: Rng::new(seed) }
    }
}

impl SearchStrategy for RandomSearch {
    fn propose(&mut self, space: &SearchSpace, history: &[Measured], count: usize) -> Vec<Point> {
        let mut taken = measured_points(history);
        let attempts = count.saturating_mul(ATTEMPTS_PER_POINT);
        fresh_random(space, &mut self.rng, &mut taken, (count, attempts))
    }
}
