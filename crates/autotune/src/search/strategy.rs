//! The `SearchStrategy` trait: what to measure next.

use super::rng::Rng;
use ptxc_core::Microseconds;
use ptxc_schedule::{Point, SearchSpace};
use std::collections::HashSet;

/// A point measured: its latency, or none where it gave no schedule or a
/// wrong one.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// The point.
    pub point: Point,
    /// Its latency, if it has one.
    pub latency: Option<Microseconds>,
}

/// Proposes points of a sketch's space to measure, from those measured so
/// far, as Ansor's search policies do.
pub trait SearchStrategy {
    /// Up to `count` points of `space` that `history` has not measured.
    fn propose(&mut self, space: &SearchSpace, history: &[Measured], count: usize) -> Vec<Point>;
}

/// A uniformly random point of `space`.
pub(crate) fn random_point(space: &SearchSpace, rng: &mut Rng) -> Point {
    let values = space.knobs().iter().map(|knob| knob.values[rng.below(knob.values.len())]);
    Point::new(values.collect())
}

/// The points `history` holds.
pub(crate) fn measured_points(history: &[Measured]) -> HashSet<Point> {
    history.iter().map(|measured| measured.point.clone()).collect()
}

/// Up to `count` random points of `space` outside `taken`, adding each to
/// it, from at most `attempts` draws.
pub(crate) fn fresh_random(
    space: &SearchSpace,
    rng: &mut Rng,
    taken: &mut HashSet<Point>,
    (count, attempts): (usize, usize),
) -> Vec<Point> {
    let mut fresh = Vec::new();
    for _ in 0..attempts {
        if fresh.len() == count {
            break;
        }
        let point = random_point(space, rng);
        if taken.insert(point.clone()) {
            fresh.push(point);
        }
    }
    fresh
}
